// Real-time audio output for the Magenta RT music engine.
//
// One `MrtAudio` object holds everything the three parties share without
// locks: the inference isolate produces 40 ms frames into a stereo SPSC ring,
// the miniaudio device callback consumes them, and the UI isolate adjusts
// parameters and reads metrics through a block of 32-bit atomic cells. The
// object is plain memory, so both Dart isolates attach to it by address.
//
// The audio callback never allocates, locks or calls into Dart.

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define MRT_EXPORT __declspec(dllexport)
#else
#define MRT_EXPORT __attribute__((visibility("default")))
#endif

// Only playback is used; everything else in miniaudio is compiled out.
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_ENGINE
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_CUSTOM_BACKEND
#define MINIAUDIO_IMPLEMENTATION
#include "../third_party/miniaudio/miniaudio.h"

#if defined(_WIN32)
#include <windows.h>
#endif

// ---- Atomics on 32-bit cells ------------------------------------------------

#if defined(__GNUC__) || defined(__clang__)
#define MRT_ALIGN(n) __attribute__((aligned(n)))
static inline uint32_t mrt_load(const volatile uint32_t* p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void mrt_store(volatile uint32_t* p, uint32_t v) {
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline uint32_t mrt_add(volatile uint32_t* p, uint32_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL);
}
#else
#include <intrin.h>
#define MRT_ALIGN(n) __declspec(align(n))
#if defined(_M_ARM64)
static inline uint32_t mrt_load(const volatile uint32_t* p) {
  return (uint32_t)_InterlockedOr((volatile long*)p, 0);
}
static inline void mrt_store(volatile uint32_t* p, uint32_t v) {
  _InterlockedExchange((volatile long*)p, (long)v);
}
#else
// x86/x64 loads are acquire and stores are release in hardware; only the
// compiler needs to be kept from reordering.
static inline uint32_t mrt_load(const volatile uint32_t* p) {
  uint32_t v = (uint32_t)__iso_volatile_load32((const volatile int*)p);
  _ReadWriteBarrier();
  return v;
}
static inline void mrt_store(volatile uint32_t* p, uint32_t v) {
  _ReadWriteBarrier();
  __iso_volatile_store32((volatile int*)p, (int)v);
}
#endif
static inline uint32_t mrt_add(volatile uint32_t* p, uint32_t v) {
  return (uint32_t)_InterlockedExchangeAdd((volatile long*)p, (long)v);
}
#endif

static inline float mrt_bits_to_f(uint32_t b) {
  float f;
  memcpy(&f, &b, sizeof f);
  return f;
}
static inline uint32_t mrt_f_to_bits(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof b);
  return b;
}

// ---- Layout -----------------------------------------------------------------

// Physical ring capacity per channel (power of two); the usable ("virtual")
// capacity is chosen at run time to trade latency for back-pressure.
#define MRT_RING_FRAMES 8192u
#define MRT_FRAME_SAMPLES 1920u
#define MRT_CTL_CELLS 64
#define MRT_NOTE_QUEUE 512u
#define MRT_SAMPLE_RATE 48000
#define MRT_STATE_PLAYING 2  // PlaybackPhase.playing in Dart

// Cell indices; mirrored by `MrtCtl` in lib/features/music/audio/.
enum {
  CTL_VOLUME_DB = 0,  // f32, UI -> audio
  CTL_PAUSED,         // i32, UI -> audio + worker
  CTL_PRIMING,        // i32, worker -> audio: silence while the ring refills
  CTL_ENV_RESTART,    // counter, worker -> audio: restart the fade-in
  CTL_RESET_REQ,      // counter, UI -> worker
  CTL_TEMPERATURE,    // f32
  CTL_TOP_K,
  CTL_CFG_STYLE,      // f32
  CTL_CFG_NOTES,      // f32
  CTL_CFG_DRUMS,      // f32
  CTL_ONSET_MODE,
  CTL_UNMASK_WIDTH,
  CTL_DRUMLESS,
  CTL_SEED,
  CTL_SEED_GEN,
  CTL_WEIGHTS_GEN,
  CTL_WEIGHT0,        // 8 x f32
  CTL_FRAME_MS = CTL_WEIGHT0 + 8,  // f32, worker -> UI
  CTL_FRAME_MS_AVG,   // f32
  CTL_FRAME_MS_MAX,   // f32
  CTL_FRAMES_GENERATED,
  CTL_STATE,
  CTL_ENCODING,       // prompt encodes in flight
  CTL_RESETS_DONE,
  CTL_UNDERRUN_EVENTS,  // audio -> UI
  CTL_UNDERRUN_FRAMES,
  CTL_PEAK_L,         // f32
  CTL_PEAK_R,         // f32
  CTL_CALLBACKS,
  CTL_FRAMES_PLAYED,
  CTL_PROMPTS_APPLIED,
  CTL_SOLO,           // i32, UI -> worker: Jam's Solo mode
  CTL_USED
};

typedef struct {
  MRT_ALIGN(64) volatile uint32_t write_pos;
  MRT_ALIGN(64) volatile uint32_t read_pos;
  MRT_ALIGN(64) volatile uint32_t vcap;
  volatile uint32_t flush_target;
  volatile uint32_t flush_gen;
  float buf[2][MRT_RING_FRAMES];
} MrtRing;

typedef struct {
  MRT_ALIGN(64) volatile uint32_t cells[MRT_CTL_CELLS];
  MRT_ALIGN(64) volatile uint32_t note_head;  // consumer
  MRT_ALIGN(64) volatile uint32_t note_tail;  // producer
  volatile int32_t notes[MRT_NOTE_QUEUE];
} MrtCtlBlock;

typedef struct MrtAudio {
  MrtRing ring;
  MrtCtlBlock ctl;
  // Consumer-private state (audio thread only).
  float gain, env, peak_l, peak_r;
  uint32_t seen_flush_gen, seen_env_restart;
  int started, timer_raised;
  ma_device device;
} MrtAudio;

static inline float cell_f(MrtAudio* a, int i) {
  return mrt_bits_to_f(mrt_load(&a->ctl.cells[i]));
}
static inline void set_cell_f(MrtAudio* a, int i, float v) {
  mrt_store(&a->ctl.cells[i], mrt_f_to_bits(v));
}

// ---- Rendering (consumer) ---------------------------------------------------

// 10 ms one-pole volume smoothing; the reset envelope reaches 99% after one
// 40 ms frame (the reference engine's attack of 1920 samples).
static const float kGainAlpha = 0.0020819f;   // 1 - exp(-1 / (0.01 * 48000))
static const float kEnvAlpha = 0.0023957f;    // 1 - exp(-4.60517 / 1920)
static const float kPeakDecay = 0.99996528f;  // exp(-1 / (0.6 * 48000))

static void mrt_render(MrtAudio* a, float* out, uint32_t frames) {
  MrtRing* r = &a->ring;
  uint32_t gen = mrt_load(&r->flush_gen);
  if (gen != a->seen_flush_gen) {
    a->seen_flush_gen = gen;
    uint32_t target = r->flush_target;
    uint32_t rp = r->read_pos;
    // Signed difference keeps this correct across 32-bit wrap-around.
    if ((int32_t)(target - rp) > 0) mrt_store(&r->read_pos, target);
  }
  uint32_t restart = mrt_load(&a->ctl.cells[CTL_ENV_RESTART]);
  if (restart != a->seen_env_restart) {
    a->seen_env_restart = restart;
    a->env = 0.0f;
  }

  int paused = mrt_load(&a->ctl.cells[CTL_PAUSED]) != 0;
  int priming = mrt_load(&a->ctl.cells[CTL_PRIMING]) != 0;
  int muted = paused || priming;
  float db = cell_f(a, CTL_VOLUME_DB);
  float target = (muted || db <= -60.0f) ? 0.0f : powf(10.0f, db / 20.0f);

  mrt_add(&a->ctl.cells[CTL_CALLBACKS], 1);
  float decay = powf(kPeakDecay, (float)frames);
  a->peak_l *= decay;
  a->peak_r *= decay;

  // Once faded out (-60 dB), a muted device leaves the ring alone so a pause
  // doesn't eat audio that is still valid when playback resumes.
  if (muted && a->gain < 1e-3f) {
    a->gain = 0.0f;
    memset(out, 0, (size_t)frames * 2 * sizeof(float));
  } else {
    uint32_t wp = mrt_load(&r->write_pos);
    uint32_t rp = r->read_pos;
    uint32_t avail = wp - rp;
    uint32_t n = avail < frames ? avail : frames;
    const uint32_t mask = MRT_RING_FRAMES - 1;
    for (uint32_t i = 0; i < n; i++) {
      out[2 * i] = r->buf[0][(rp + i) & mask];
      out[2 * i + 1] = r->buf[1][(rp + i) & mask];
    }
    mrt_store(&r->read_pos, rp + n);
    if (n < frames) {
      memset(out + 2 * n, 0, (size_t)(frames - n) * 2 * sizeof(float));
      // Only a running session can drop out: before the first frame is ready
      // (load, priming, resume) silence is expected, not a dropout.
      if (!muted && mrt_load(&a->ctl.cells[CTL_STATE]) == MRT_STATE_PLAYING) {
        mrt_add(&a->ctl.cells[CTL_UNDERRUN_EVENTS], 1);
        mrt_add(&a->ctl.cells[CTL_UNDERRUN_FRAMES], frames - n);
      }
    }
    mrt_add(&a->ctl.cells[CTL_FRAMES_PLAYED], n);
    float g = a->gain, e = a->env, pl = a->peak_l, pr = a->peak_r;
    for (uint32_t i = 0; i < frames; i++) {
      g += (target - g) * kGainAlpha;
      e += (1.0f - e) * kEnvAlpha;
      float k = g * e;
      float l = out[2 * i] * k, rr = out[2 * i + 1] * k;
      out[2 * i] = l;
      out[2 * i + 1] = rr;
      float al = fabsf(l), ar = fabsf(rr);
      if (al > pl) pl = al;
      if (ar > pr) pr = ar;
    }
    a->gain = g;
    a->env = e;
    a->peak_l = pl;
    a->peak_r = pr;
  }
  set_cell_f(a, CTL_PEAK_L, a->peak_l);
  set_cell_f(a, CTL_PEAK_R, a->peak_r);
}

static void data_callback(ma_device* dev, void* out, const void* in,
                          ma_uint32 frames) {
  (void)in;
  mrt_render((MrtAudio*)dev->pUserData, (float*)out, frames);
}

// ---- Lifecycle --------------------------------------------------------------

MRT_EXPORT MrtAudio* mrt_audio_create(void) {
  // The cursors are 64-byte aligned to keep producer and consumer off each
  // other's cache lines, so the object must be allocated that way too.
#if defined(_WIN32)
  MrtAudio* a = (MrtAudio*)_aligned_malloc(sizeof(MrtAudio), 64);
#else
  MrtAudio* a = NULL;
  if (posix_memalign((void**)&a, 64, sizeof(MrtAudio)) != 0) a = NULL;
#endif
  if (!a) return NULL;
  memset(a, 0, sizeof(MrtAudio));
  mrt_store(&a->ring.vcap, 2048);
  // The reset envelope starts open; the worker closes it on every reset.
  a->env = 1.0f;
  set_cell_f(a, CTL_VOLUME_DB, 0.0f);
  mrt_store(&a->ctl.cells[CTL_PAUSED], 1);
  set_cell_f(a, CTL_TEMPERATURE, 1.0f);
  mrt_store(&a->ctl.cells[CTL_TOP_K], 100);
  set_cell_f(a, CTL_CFG_STYLE, 3.0f);
  set_cell_f(a, CTL_CFG_NOTES, 5.0f);
  set_cell_f(a, CTL_CFG_DRUMS, 1.0f);
  set_cell_f(a, CTL_WEIGHT0, 1.0f);
  return a;
}

#if defined(_WIN32)
typedef unsigned int(WINAPI* TimePeriodFn)(unsigned int);
static void win_time_period(int begin) {
  HMODULE m = LoadLibraryA("winmm.dll");
  if (!m) return;
  TimePeriodFn fn =
      (TimePeriodFn)GetProcAddress(m, begin ? "timeBeginPeriod" : "timeEndPeriod");
  if (fn) fn(1);
  FreeLibrary(m);
}
#endif

MRT_EXPORT void mrt_audio_stop(MrtAudio* a) {
  if (!a || !a->started) return;
  ma_device_uninit(&a->device);
  a->started = 0;
#if defined(_WIN32)
  // Dart's 1-2 ms back-pressure sleeps need a 1 ms system timer.
  if (a->timer_raised) win_time_period(0);
  a->timer_raised = 0;
#endif
}

MRT_EXPORT void mrt_audio_destroy(MrtAudio* a) {
  if (!a) return;
  mrt_audio_stop(a);
#if defined(_WIN32)
  _aligned_free(a);
#else
  free(a);
#endif
}

// Opens the default playback device (48 kHz stereo float; miniaudio converts
// when the device runs at another rate). Returns 0 or a miniaudio result.
MRT_EXPORT int mrt_audio_start(MrtAudio* a, char* err, int err_len) {
  if (a->started) return 0;
  ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
  cfg.playback.format = ma_format_f32;
  cfg.playback.channels = 2;
  cfg.sampleRate = MRT_SAMPLE_RATE;
  cfg.performanceProfile = ma_performance_profile_low_latency;
  cfg.dataCallback = data_callback;
  cfg.pUserData = a;
  ma_result res = ma_device_init(NULL, &cfg, &a->device);
  if (res == MA_SUCCESS) res = ma_device_start(&a->device);
  if (res != MA_SUCCESS) {
    // A failed init cleans up after itself; a failed start does not.
    if (ma_device_get_state(&a->device) != ma_device_state_uninitialized)
      ma_device_uninit(&a->device);
    if (err && err_len > 0) {
      strncpy(err, ma_result_description(res), (size_t)err_len - 1);
      err[err_len - 1] = 0;
    }
    return (int)res;
  }
  a->started = 1;
#if defined(_WIN32)
  win_time_period(1);
  a->timer_raised = 1;
#endif
  return 0;
}

MRT_EXPORT int mrt_audio_is_started(MrtAudio* a) { return a->started; }

// Frames of device-side buffering (period x periods) at 48 kHz.
MRT_EXPORT int mrt_audio_device_latency_frames(MrtAudio* a) {
  if (!a->started) return 0;
  ma_device* d = &a->device;
  double f = (double)d->playback.internalPeriodSizeInFrames *
             d->playback.internalPeriods;
  if (d->playback.internalSampleRate > 0)
    f = f * MRT_SAMPLE_RATE / d->playback.internalSampleRate;
  return (int)(f + 0.5);
}

MRT_EXPORT int mrt_audio_device_sample_rate(MrtAudio* a) {
  return a->started ? (int)a->device.playback.internalSampleRate : 0;
}

// Fills `out` (interleaved stereo) through the same path as the device
// callback. For tests and offline use; never while the device is started.
MRT_EXPORT int mrt_audio_render(MrtAudio* a, float* out, int frames) {
  if (a->started) return -1;
  mrt_render(a, out, (uint32_t)frames);
  return 0;
}

// ---- Ring (producer side) ---------------------------------------------------

MRT_EXPORT int mrt_ring_physical_capacity(void) { return (int)MRT_RING_FRAMES; }

MRT_EXPORT void mrt_ring_set_virtual_capacity(MrtAudio* a, int frames) {
  uint32_t v = frames < 1 ? 1u : (uint32_t)frames;
  if (v > MRT_RING_FRAMES) v = MRT_RING_FRAMES;
  mrt_store(&a->ring.vcap, v);
}

MRT_EXPORT int mrt_ring_virtual_capacity(MrtAudio* a) {
  return (int)mrt_load(&a->ring.vcap);
}

MRT_EXPORT int mrt_ring_available(MrtAudio* a) {
  return (int)(mrt_load(&a->ring.write_pos) - mrt_load(&a->ring.read_pos));
}

// Frames the producer may write now; `physical` ignores the virtual cap
// (used for the priming burst after a reset).
MRT_EXPORT int mrt_ring_free(MrtAudio* a, int physical) {
  uint32_t cap = physical ? MRT_RING_FRAMES : mrt_load(&a->ring.vcap);
  uint32_t avail = (uint32_t)mrt_ring_available(a);
  return cap > avail ? (int)(cap - avail) : 0;
}

// Writes `frames` of planar stereo, all or nothing. Returns 1 when written.
MRT_EXPORT int mrt_ring_write(MrtAudio* a, const float* left,
                              const float* right, int frames, int physical) {
  if (frames < 0 || mrt_ring_free(a, physical) < frames) return 0;
  MrtRing* r = &a->ring;
  uint32_t wp = r->write_pos;
  const uint32_t mask = MRT_RING_FRAMES - 1;
  for (int i = 0; i < frames; i++) {
    r->buf[0][(wp + i) & mask] = left[i];
    r->buf[1][(wp + i) & mask] = right[i];
  }
  mrt_store(&r->write_pos, wp + (uint32_t)frames);
  return 1;
}

// Producer-side flush: the consumer skips everything written so far. Frames
// written after this call are kept, whichever thread notices first.
MRT_EXPORT void mrt_ring_flush(MrtAudio* a) {
  a->ring.flush_target = a->ring.write_pos;
  mrt_add(&a->ring.flush_gen, 1);
}

// ---- Control block ----------------------------------------------------------

MRT_EXPORT int mrt_ctl_cells(void) { return CTL_USED; }

MRT_EXPORT int32_t mrt_ctl_get_i32(MrtAudio* a, int i) {
  return (int32_t)mrt_load(&a->ctl.cells[i]);
}
MRT_EXPORT void mrt_ctl_set_i32(MrtAudio* a, int i, int32_t v) {
  mrt_store(&a->ctl.cells[i], (uint32_t)v);
}
MRT_EXPORT int32_t mrt_ctl_add_i32(MrtAudio* a, int i, int32_t v) {
  return (int32_t)mrt_add(&a->ctl.cells[i], (uint32_t)v) + v;
}
MRT_EXPORT float mrt_ctl_get_f32(MrtAudio* a, int i) { return cell_f(a, i); }
MRT_EXPORT void mrt_ctl_set_f32(MrtAudio* a, int i, float v) {
  set_cell_f(a, i, v);
}

// Note events UI -> worker (single producer, single consumer). Returns 0
// when the queue is full.
MRT_EXPORT int mrt_ctl_note_push(MrtAudio* a, int32_t ev) {
  MrtCtlBlock* c = &a->ctl;
  uint32_t t = c->note_tail;
  if (t - mrt_load(&c->note_head) >= MRT_NOTE_QUEUE) return 0;
  c->notes[t % MRT_NOTE_QUEUE] = ev;
  mrt_store(&c->note_tail, t + 1);
  return 1;
}

// Returns 1 and stores the event in `*ev`, or 0 when empty.
MRT_EXPORT int mrt_ctl_note_pop(MrtAudio* a, int32_t* ev) {
  MrtCtlBlock* c = &a->ctl;
  uint32_t h = c->note_head;
  if (h == mrt_load(&c->note_tail)) return 0;
  *ev = c->notes[h % MRT_NOTE_QUEUE];
  mrt_store(&c->note_head, h + 1);
  return 1;
}
