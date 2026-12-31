// Entry points of the `mrt_audio` code asset (native/mrt_audio.c, built by
// hook/build.dart). All calls are leaf calls: they never block or call back.
// ignore_for_file: non_constant_identifier_names
import 'dart:ffi';

@Native<Pointer<Void> Function()>(isLeaf: true)
external Pointer<Void> mrt_audio_create();

@Native<Void Function(Pointer<Void>)>(isLeaf: true)
external void mrt_audio_destroy(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>, Pointer<Uint8>, Int32)>(isLeaf: true)
external int mrt_audio_start(Pointer<Void> a, Pointer<Uint8> err, int errLen);

@Native<Void Function(Pointer<Void>)>(isLeaf: true)
external void mrt_audio_stop(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>)>(isLeaf: true)
external int mrt_audio_is_started(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>)>(isLeaf: true)
external int mrt_audio_device_latency_frames(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>)>(isLeaf: true)
external int mrt_audio_device_sample_rate(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>, Pointer<Float>, Int32)>(isLeaf: true)
external int mrt_audio_render(Pointer<Void> a, Pointer<Float> out, int frames);

@Native<Int32 Function()>(isLeaf: true)
external int mrt_ring_physical_capacity();

@Native<Void Function(Pointer<Void>, Int32)>(isLeaf: true)
external void mrt_ring_set_virtual_capacity(Pointer<Void> a, int frames);

@Native<Int32 Function(Pointer<Void>)>(isLeaf: true)
external int mrt_ring_virtual_capacity(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>)>(isLeaf: true)
external int mrt_ring_available(Pointer<Void> a);

@Native<Int32 Function(Pointer<Void>, Int32)>(isLeaf: true)
external int mrt_ring_free(Pointer<Void> a, int physical);

@Native<
  Int32 Function(Pointer<Void>, Pointer<Float>, Pointer<Float>, Int32, Int32)
>(isLeaf: true)
external int mrt_ring_write(
  Pointer<Void> a,
  Pointer<Float> left,
  Pointer<Float> right,
  int frames,
  int physical,
);

@Native<Void Function(Pointer<Void>)>(isLeaf: true)
external void mrt_ring_flush(Pointer<Void> a);

@Native<Int32 Function()>(isLeaf: true)
external int mrt_ctl_cells();

@Native<Int32 Function(Pointer<Void>, Int32)>(isLeaf: true)
external int mrt_ctl_get_i32(Pointer<Void> a, int i);

@Native<Void Function(Pointer<Void>, Int32, Int32)>(isLeaf: true)
external void mrt_ctl_set_i32(Pointer<Void> a, int i, int v);

@Native<Int32 Function(Pointer<Void>, Int32, Int32)>(isLeaf: true)
external int mrt_ctl_add_i32(Pointer<Void> a, int i, int v);

@Native<Float Function(Pointer<Void>, Int32)>(isLeaf: true)
external double mrt_ctl_get_f32(Pointer<Void> a, int i);

@Native<Void Function(Pointer<Void>, Int32, Float)>(isLeaf: true)
external void mrt_ctl_set_f32(Pointer<Void> a, int i, double v);

@Native<Int32 Function(Pointer<Void>, Int32)>(isLeaf: true)
external int mrt_ctl_note_push(Pointer<Void> a, int ev);

@Native<Int32 Function(Pointer<Void>, Pointer<Int32>)>(isLeaf: true)
external int mrt_ctl_note_pop(Pointer<Void> a, Pointer<Int32> ev);
