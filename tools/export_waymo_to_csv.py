#!/usr/bin/env python3
"""Export uncompressed Waymo Perception TFRecords to paired benchmark CSVs.

Does not import TensorFlow. Each input file must be one Perception segment:
uncompressed TFRecord framing, one nonempty Frame.context.name, and
waymo_open_dataset.dataset_pb2.Frame records. Image and LiDAR payloads are
parsed as opaque bytes and are not decoded.

Obtain compatible bindings without the TensorFlow wheel by compiling the
field-number-compatible protos in tools/waymo_proto (see README). Checksums
are CRC-32C (Castagnoli) with the TensorFlow TFRecord mask, implemented here
so a checksum package is not required. The polynomial check value
CRC-32C("123456789") == 0xE3069283.
"""

import argparse
import hashlib
import math
import os
import struct
import sys
from pathlib import Path

DET_HEADER = "frame_id,timestamp,ego_x,ego_y,ego_yaw,det_x,det_y,size_x,size_y,heading,score"
GT_HEADER = "frame_id,timestamp,gt_id,world_x,world_y,size_x,size_y,world_heading"
SENTINEL = "nan,nan,nan,nan,nan,nan"
MAX_RECORD_BYTES = 256 * 1024 * 1024
FORWARD_EPS = 1e-8
TFRECORD_MASK_DELTA = 0xA282EAD8


class ExportError(Exception):
    """A handled conversion failure. No partial CSV pair is published."""


def _crc32c_table():
    poly = 0x82F63B78
    table = []
    for index in range(256):
        crc = index
        for _ in range(8):
            crc = (crc >> 1) ^ poly if crc & 1 else crc >> 1
        table.append(crc)
    return table


_CRC32C_TABLE = _crc32c_table()


def crc32c(data):
    """Castagnoli CRC-32C. Matches the standard check value 0xE3069283."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def mask_crc(crc):
    """TensorFlow TFRecord mask: rotate right 15, then add 0xA282EAD8."""
    rotated = ((crc >> 15) | (crc << 17)) & 0xFFFFFFFF
    return (rotated + TFRECORD_MASK_DELTA) & 0xFFFFFFFF


def format_number(value):
    if not math.isfinite(value):
        raise ExportError(f"refusing to emit a non-finite number {value!r}")
    return format(value, ".17g")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                return digest.hexdigest()
            digest.update(chunk)


def load_frame_class():
    try:
        from waymo_open_dataset.dataset_pb2 import Frame
    except ImportError as exc:
        raise ExportError(
            "cannot import waymo_open_dataset.dataset_pb2.Frame "
            f"({exc}). Compile tools/waymo_proto and put it on PYTHONPATH; "
            "do not install the TensorFlow waymo-open-dataset wheel. See README."
        ) from exc
    return Frame


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, help="one Perception .tfrecord file")
    parser.add_argument(
        "--input-dir",
        action="append",
        default=[],
        type=Path,
        help="directory of .tfrecord files; repeatable; not recursive",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for paired CSVs")
    parser.add_argument("--max-segments", type=int, default=None, help="positive limit applied after dedup")
    parser.add_argument(
        "--vehicle-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep TYPE_VEHICLE laser labels (default); --no-vehicle-only keeps every type",
    )
    return parser.parse_args(argv)


def discover_inputs(args):
    if (args.input_file is None) == (len(args.input_dir) == 0):
        raise ExportError("pass exactly one of --input-file or --input-dir")
    if args.max_segments is not None and args.max_segments < 1:
        raise ExportError("--max-segments must be a positive integer")

    discovered = []
    if args.input_file is not None:
        path = args.input_file
        if not path.is_file():
            raise ExportError(f"--input-file is not a file: {path}")
        if not path.name.endswith(".tfrecord"):
            raise ExportError(f"--input-file must end with .tfrecord: {path}")
        discovered.append(path.resolve())
    else:
        for directory in args.input_dir:
            if not directory.is_dir():
                raise ExportError(f"--input-dir is not a directory: {directory}")
            matches = sorted(
                entry.resolve()
                for entry in directory.iterdir()
                if entry.is_file() and entry.name.endswith(".tfrecord")
            )
            discovered.extend(matches)

    ordered = []
    seen_paths = set()
    by_basename = {}
    for path in discovered:
        real = path.resolve()
        key = os.path.realpath(real)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        digest = sha256_file(real)
        previous = by_basename.get(real.name)
        if previous is None:
            by_basename[real.name] = (key, digest, real)
            ordered.append(real)
            continue
        prev_key, prev_digest, prev_path = previous
        if prev_key == key:
            continue
        if prev_digest == digest:
            continue
        raise ExportError(
            "same basename with different contents; refusing to choose or overwrite: "
            f"{prev_path} and {real}"
        )

    ordered.sort(key=lambda item: os.path.realpath(item))
    if args.max_segments is not None:
        ordered = ordered[: args.max_segments]
    if not ordered:
        raise ExportError("no .tfrecord inputs after discovery")
    return ordered


def _read_exact(handle, count, path, record_index, what):
    buf = bytearray()
    while len(buf) < count:
        chunk = handle.read(count - len(buf))
        if not chunk:
            raise ExportError(
                f"{path}: record {record_index}: truncated TFRecord while reading {what} "
                f"(got {len(buf)} of {count} bytes)"
            )
        buf.extend(chunk)
    return bytes(buf)


def iter_records(path):
    with path.open("rb") as handle:
        record_index = 0
        while True:
            length_raw = handle.read(8)
            if not length_raw:
                return
            if len(length_raw) < 8:
                raise ExportError(
                    f"{path}: record {record_index}: truncated TFRecord length field "
                    f"({len(length_raw)} of 8 bytes)"
                )
            length = struct.unpack("<Q", length_raw)[0]
            length_crc_raw = _read_exact(handle, 4, path, record_index, "length checksum")
            length_crc = struct.unpack("<I", length_crc_raw)[0]
            expected = mask_crc(crc32c(length_raw))
            if length_crc != expected:
                if length_raw[:2] == b"\x1f\x8b" or length_raw[:2] in (b"\x78\x01", b"\x78\x9c", b"\x78\xda"):
                    raise ExportError(f"{path}: record {record_index}: unsupported compressed input")
                raise ExportError(
                    f"{path}: record {record_index}: length checksum mismatch "
                    f"(stored {length_crc:#010x}, computed {expected:#010x})"
                )
            if length > MAX_RECORD_BYTES:
                raise ExportError(
                    f"{path}: record {record_index}: record length {length} exceeds "
                    f"{MAX_RECORD_BYTES} bytes; refusing to allocate"
                )
            payload = _read_exact(handle, length, path, record_index, "payload")
            data_crc_raw = _read_exact(handle, 4, path, record_index, "payload checksum")
            data_crc = struct.unpack("<I", data_crc_raw)[0]
            expected_data = mask_crc(crc32c(payload))
            if data_crc != expected_data:
                raise ExportError(
                    f"{path}: record {record_index}: payload checksum mismatch "
                    f"(stored {data_crc:#010x}, computed {expected_data:#010x})"
                )
            yield record_index, payload
            record_index += 1


def parse_frame(payload, path, record_index, frame_cls):
    frame = frame_cls()
    try:
        consumed = frame.ParseFromString(payload)
    except Exception as exc:
        if payload[:2] == b"\x1f\x8b" or payload[:2] in (b"\x78\x01", b"\x78\x9c", b"\x78\xda"):
            raise ExportError(
                f"{path}: record {record_index}: unsupported compressed input"
            ) from exc
        raise ExportError(f"{path}: record {record_index}: protobuf parse error: {exc}") from exc
    if consumed is not None and consumed != len(payload):
        raise ExportError(
            f"{path}: record {record_index}: protobuf parse consumed {consumed} of {len(payload)} bytes"
        )
    if not frame.HasField("context") or not frame.context.name:
        raise ExportError(
            f"{path}: record {record_index}: non-Perception payload "
            "(missing nonempty Frame.context.name)"
        )
    return frame


def require_pose(frame, path, record_index):
    if not frame.HasField("timestamp_micros"):
        raise ExportError(f"{path}: record {record_index}: missing timestamp_micros")
    if not frame.HasField("pose") or len(frame.pose.transform) != 16:
        raise ExportError(
            f"{path}: record {record_index}: pose must be a present 16-element row-major transform"
        )
    values = list(frame.pose.transform)
    if any(not math.isfinite(value) for value in values):
        raise ExportError(f"{path}: record {record_index}: pose contains a non-finite element")
    forward = math.hypot(values[0], values[4])
    if not (forward > FORWARD_EPS):
        raise ExportError(
            f"{path}: record {record_index}: pose has no usable XY forward direction"
        )
    yaw = math.atan2(values[4], values[0])
    return values[3], values[7], yaw


def csv_safe_id(label_id, path, record_index, frame_id):
    if label_id is None or label_id == "":
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: label id is empty"
        )
    if label_id != label_id.strip() or any(ch.isspace() for ch in (label_id[0], label_id[-1])):
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: "
            f"label id {label_id!r} has surrounding whitespace"
        )
    if any(ch in label_id for ch in (",", '"', "\n", "\r")):
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: "
            f"label id {label_id!r} is not CSV-safe"
        )
    return label_id


def selected_label(label, vehicle_only):
    if not vehicle_only:
        return True
    return label.HasField("type") and label.type == label.TYPE_VEHICLE


def export_label(label, path, record_index, frame_id):
    if not label.HasField("box"):
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: "
            f"label {label.id!r} has no box"
        )
    box = label.box
    missing = [
        name
        for name in ("center_x", "center_y", "length", "width", "heading")
        if not box.HasField(name)
    ]
    if missing:
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: label {label.id!r} "
            f"missing box field(s) {', '.join(missing)}; refusing to coerce to zero"
        )
    values = {
        "center_x": box.center_x,
        "center_y": box.center_y,
        "length": box.length,
        "width": box.width,
        "heading": box.heading,
    }
    for name, value in values.items():
        if not math.isfinite(value):
            raise ExportError(
                f"{path}: record {record_index}: frame {frame_id}: label {label.id!r} "
                f"box.{name} is not finite"
            )
    if not (box.length > 0.0 and box.width > 0.0):
        raise ExportError(
            f"{path}: record {record_index}: frame {frame_id}: label {label.id!r} "
            "length and width must be strictly positive"
        )
    return values


def world_pose(det_x, det_y, heading, ego_x, ego_y, ego_yaw):
    cosine = math.cos(ego_yaw)
    sine = math.sin(ego_yaw)
    world_x = cosine * det_x - sine * det_y + ego_x
    world_y = sine * det_x + cosine * det_y + ego_y
    world_heading = math.atan2(math.sin(heading + ego_yaw), math.cos(heading + ego_yaw))
    return world_x, world_y, world_heading


def segment_filename(name, path):
    if not name or name in (".", "..") or "/" in name or "\\" in name or name != Path(name).name:
        raise ExportError(f"{path}: context.name {name!r} is not a safe single path component")
    return name


def convert_file(path, output_dir, vehicle_only, frame_cls, published_names):
    det_lines = [DET_HEADER]
    gt_lines = [GT_HEADER]
    context_name = None
    origin_x = None
    origin_y = None
    origin_timestamp = None
    previous_timestamp = None
    frame_id = 0
    record_count = 0

    for record_index, payload in iter_records(path):
        record_count += 1
        frame = parse_frame(payload, path, record_index, frame_cls)
        name = frame.context.name
        if context_name is None:
            context_name = name
        elif name != context_name:
            raise ExportError(
                f"{path}: record {record_index}: mixed context {name!r} "
                f"(segment is {context_name!r})"
            )
        translation_x, translation_y, yaw = require_pose(frame, path, record_index)
        timestamp = frame.timestamp_micros
        if origin_timestamp is None:
            origin_timestamp = timestamp
            origin_x = translation_x
            origin_y = translation_y
        elif timestamp <= previous_timestamp:
            raise ExportError(
                f"{path}: record {record_index}: timestamp_micros {timestamp} is not "
                f"strictly greater than {previous_timestamp}"
            )
        previous_timestamp = timestamp
        seconds = (timestamp - origin_timestamp) / 1_000_000.0
        timestamp_token = format_number(seconds)
        ego_x = translation_x - origin_x
        ego_y = translation_y - origin_y
        ego_token = (
            f"{frame_id},{timestamp_token},{format_number(ego_x)},"
            f"{format_number(ego_y)},{format_number(yaw)}"
        )

        chosen = []
        seen_ids = set()
        for label in frame.laser_labels:
            if not selected_label(label, vehicle_only):
                continue
            label_id = csv_safe_id(label.id, path, record_index, frame_id)
            if label_id in seen_ids:
                raise ExportError(
                    f"{path}: record {record_index}: frame {frame_id}: "
                    f"duplicate label id {label_id!r}"
                )
            seen_ids.add(label_id)
            box = export_label(label, path, record_index, frame_id)
            chosen.append((label_id, box))

        if not chosen:
            det_lines.append(f"{ego_token},{SENTINEL}")
        else:
            for label_id, box in chosen:
                det_lines.append(
                    f"{ego_token},{format_number(box['center_x'])},{format_number(box['center_y'])},"
                    f"{format_number(box['length'])},{format_number(box['width'])},"
                    f"{format_number(box['heading'])},1"
                )
                world_x, world_y, world_heading = world_pose(
                    box["center_x"], box["center_y"], box["heading"], ego_x, ego_y, yaw
                )
                gt_lines.append(
                    f"{frame_id},{timestamp_token},{label_id},{format_number(world_x)},"
                    f"{format_number(world_y)},{format_number(box['length'])},"
                    f"{format_number(box['width'])},{format_number(world_heading)}"
                )
        frame_id += 1

    if record_count == 0 or context_name is None:
        raise ExportError(f"{path}: expected one nonempty Frame.context.name per input file")

    safe_name = segment_filename(context_name, path)
    if safe_name in published_names:
        raise ExportError(f"{path}: output segment name {safe_name!r} already published by this run")
    publish_pair(output_dir, safe_name, det_lines, gt_lines)
    published_names.add(safe_name)
    print(
        f"exported {safe_name}: frames={record_count} "
        f"detections={len(det_lines) - 1} ground_truth={len(gt_lines) - 1}",
        file=sys.stderr,
    )


def publish_pair(output_dir, name, det_lines, gt_lines):
    output_dir.mkdir(parents=True, exist_ok=True)
    det_final = output_dir / f"{name}_detections.csv"
    gt_final = output_dir / f"{name}_ground_truth.csv"
    det_tmp = output_dir / f".{name}_detections.csv.partial"
    gt_tmp = output_dir / f".{name}_ground_truth.csv.partial"
    det_bak = output_dir / f".{name}_detections.csv.bak"
    gt_bak = output_dir / f".{name}_ground_truth.csv.bak"
    for temporary in (det_tmp, gt_tmp, det_bak, gt_bak):
        if temporary.exists():
            temporary.unlink()

    def write_lines(path, lines):
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    try:
        write_lines(det_tmp, det_lines)
        write_lines(gt_tmp, gt_lines)
        if det_final.exists():
            os.replace(det_final, det_bak)
        if gt_final.exists():
            os.replace(gt_final, gt_bak)
        os.replace(det_tmp, det_final)
        try:
            os.replace(gt_tmp, gt_final)
        except OSError:
            if det_final.exists():
                det_final.unlink()
            if det_bak.exists():
                os.replace(det_bak, det_final)
            if gt_bak.exists() and not gt_final.exists():
                os.replace(gt_bak, gt_final)
            raise
        for backup in (det_bak, gt_bak):
            if backup.exists():
                backup.unlink()
    except Exception:
        for temporary in (det_tmp, gt_tmp):
            if temporary.exists():
                temporary.unlink()
        raise
    finally:
        for temporary in (det_tmp, gt_tmp):
            if temporary.exists():
                temporary.unlink()


def main(argv):
    try:
        args = parse_args(argv)
        frame_cls = load_frame_class()
        inputs = discover_inputs(args)
        published = set()
        for path in inputs:
            convert_file(path, args.output_dir, args.vehicle_only, frame_cls, published)
    except ExportError as exc:
        print(f"export_waymo_to_csv: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
