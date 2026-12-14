// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Minimal C11 PipeWire Audio/Sink bridge for `beatdropd --pipewire-sink`.
 *
 * Exposes a native "Built-in Speakers" PipeWire sink (`media.class = Audio/Sink`,
 * 48 kHz stereo F32_LE), forwards desktop `channelVolumes` / `mute` as Apple-style
 * perceptual `mvsc` (0..1) while suppressing PipeWire soft-volume double-scaling,
 * and delivers audio chunks to Rust via `beatdrop_pw_audio_cb`.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/param/props.h>
#include <spa/pod/builder.h>
#include <spa/pod/parser.h>

typedef bool (*beatdrop_pw_audio_cb)(void *userdata,
                                     const float *interleaved_stereo,
                                     uint32_t frames,
                                     float mvsc,
                                     bool active,
                                     bool muted);

struct beatdrop_pw_ctx {
    struct pw_main_loop *loop;
    struct pw_stream *stream;
    struct spa_hook stream_listener;
    beatdrop_pw_audio_cb cb;
    void *userdata;
    uint32_t sample_rate;
    uint32_t period_frames;
    float mvsc;
    float channel_gain;
    float master_gain;
    float soft_gain;
    int error;
    unsigned settling;
    bool muted;
    bool soft_muted;
    bool active;
    bool updating_soft_vol;
};

static void on_signal(void *data, int signal_number)
{
    struct beatdrop_pw_ctx *ctx = data;
    (void)signal_number;
    pw_main_loop_quit(ctx->loop);
}

static bool silenced(const struct beatdrop_pw_ctx *ctx)
{
    return ctx->error || ctx->muted || ctx->soft_muted || !(ctx->mvsc > 0.0f);
}

static void fail_closed(struct beatdrop_pw_ctx *ctx, int error)
{
    if (!ctx->error) {
        ctx->error = error;
        ctx->cb(ctx->userdata, NULL, 0, 0.0f, false, true);
        pw_main_loop_quit(ctx->loop);
    }
}

/* Never reconnect an existing sink with stale controls after IPC failure. */
static void deliver(struct beatdrop_pw_ctx *ctx, const float *samples, uint32_t frames,
                    bool active, bool muted)
{
    if (!ctx->error && !ctx->cb(ctx->userdata, samples, frames, ctx->mvsc, active, muted)) {
        ctx->error = -EPIPE;
        pw_main_loop_quit(ctx->loop);
    }
}

static void on_state_changed(void *data,
                             enum pw_stream_state old_state,
                             enum pw_stream_state state,
                             const char *error)
{
    struct beatdrop_pw_ctx *ctx = data;
    (void)old_state;
    ctx->active = (state == PW_STREAM_STATE_STREAMING);
    if (!ctx->active && ctx->cb) {
        deliver(ctx, NULL, 0, false, silenced(ctx));
    }
    if (state == PW_STREAM_STATE_ERROR) {
        fprintf(stderr, "beatdropd-pw: stream error: %s\n", error ? error : "unknown");
        fail_closed(ctx, -EIO);
    }
}

/* Intercept Props before the adapter applies them. Updating the published
 * parameters alone leaves channelVolumes applied a second time in the mixer.
 * Report the effective logical gain while explicitly keeping software gain
 * at unity in the SAME update. Rust enforces mute on every outgoing packet. */
static void apply_controls(struct beatdrop_pw_ctx *ctx, bool was_silent)
{
    uint8_t buf[512];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
    const float unity[2] = { 1.0f, 1.0f };
    const float gain = fminf(ctx->soft_gain, ctx->channel_gain * ctx->master_gain);
    const float channels[2] = { gain, gain };
    const struct spa_pod *props = spa_pod_builder_add_object(
        &b, SPA_TYPE_OBJECT_Props, SPA_PARAM_Props,
        SPA_PROP_volume, SPA_POD_Float(1.0f),
        SPA_PROP_channelVolumes, SPA_POD_Array(sizeof(float), SPA_TYPE_Float, 2, channels),
        SPA_PROP_mute, SPA_POD_Bool(ctx->muted || ctx->soft_muted),
        SPA_PROP_softMute, SPA_POD_Bool(false),
        SPA_PROP_softVolumes, SPA_POD_Array(sizeof(float), SPA_TYPE_Float, 2, unity));
    if (!props) {
        fail_closed(ctx, -ENOSPC);
        return;
    }

    /* Main-loop callbacks are serialized. Clear partial Rust periods before
     * accepting any data with changed controls. During reductions, discard two
     * more buffers and send silence for the DSP gain ramp. An IPC packet or
     * device period already queued before the event cannot be withdrawn. */
    const float previous = ctx->mvsc;
    ctx->mvsc = cbrtf(gain);
    if (ctx->active && (previous != ctx->mvsc || was_silent != silenced(ctx))) {
        deliver(ctx, NULL, 0, false, silenced(ctx));
        if (ctx->mvsc < previous || was_silent)
            ctx->settling = 2;
    }

    ctx->updating_soft_vol = true;
    const int rc = pw_stream_set_param(ctx->stream, SPA_PARAM_Props, props);
    ctx->updating_soft_vol = false;
    if (rc < 0)
        fail_closed(ctx, rc);
}

/* IPC has a single gain for both channels. Never raise the quieter side. */
static bool stereo_gain(const struct spa_pod *pod, float *gain)
{
    uint32_t n, size, type;
    const float *v = spa_pod_get_array_full(pod, &n, &size, &type);
    if (!v || n != 2 || size != sizeof(float) || type != SPA_TYPE_Float ||
        !isfinite(v[0]) || !isfinite(v[1]) || v[0] < 0 || v[1] < 0)
        return false;
    *gain = fminf(1.0f, fminf(v[0], v[1]));
    return true;
}

static void on_param_changed(void *data, uint32_t id, const struct spa_pod *param)
{
    struct beatdrop_pw_ctx *ctx = data;
    if (!param || id != SPA_PARAM_Props || ctx->updating_soft_vol || ctx->error)
        return;
    if (!spa_pod_is_object(param)) {
        fail_closed(ctx, -EINVAL);
        return;
    }
    const struct spa_pod_prop *prop;
    const struct spa_pod_object *obj = (const struct spa_pod_object *)param;
    bool changed = false;
    const bool was_silent = silenced(ctx);
    SPA_POD_OBJECT_FOREACH(obj, prop) {
        switch (prop->key) {
        case SPA_PROP_mute:
            if (spa_pod_get_bool(&prop->value, &ctx->muted) < 0)
                goto invalid;
            break;
        case SPA_PROP_softMute:
            if (spa_pod_get_bool(&prop->value, &ctx->soft_muted) < 0)
                goto invalid;
            break;
        case SPA_PROP_channelVolumes:
            if (!stereo_gain(&prop->value, &ctx->channel_gain))
                goto invalid;
            break;
        case SPA_PROP_softVolumes:
            if (!stereo_gain(&prop->value, &ctx->soft_gain))
                goto invalid;
            break;
        case SPA_PROP_volume:
            if (spa_pod_get_float(&prop->value, &ctx->master_gain) < 0 ||
                !isfinite(ctx->master_gain) || ctx->master_gain < 0)
                goto invalid;
            ctx->master_gain = fminf(1.0f, ctx->master_gain);
            break;
        default:
            continue;
        }
        changed = true;
    }
    if (changed)
        apply_controls(ctx, was_silent);
    return;
invalid:
    fail_closed(ctx, -EINVAL);
}

static void on_process(void *data)
{
    struct beatdrop_pw_ctx *ctx = data;
    struct pw_buffer *b = pw_stream_dequeue_buffer(ctx->stream);
    if (!b)
        return;

    struct spa_buffer *buf = b->buffer;
    if (buf->n_datas > 0 && buf->datas[0].data && buf->datas[0].chunk) {
        const struct spa_chunk *chunk = buf->datas[0].chunk;
        const uint32_t maxsize = buf->datas[0].maxsize;
        const uint32_t stride = 2 * sizeof(float);
        if (chunk->offset <= maxsize && chunk->size <= maxsize - chunk->offset) {
            uint32_t n_frames = chunk->size / stride;
            const uint8_t *base = (const uint8_t *)buf->datas[0].data + chunk->offset;
            if (n_frames > 0 && ctx->cb) {
                const bool muted = silenced(ctx);
                const bool settling = !muted && ctx->settling > 0;
                if (settling)
                    ctx->settling--;
                if (muted || settling || !ctx->active)
                    deliver(ctx, NULL, n_frames, ctx->active && !settling, muted);
                else
                    deliver(ctx, (const float *)base, n_frames, true, false);
            }
        }
    }

    pw_stream_queue_buffer(ctx->stream, b);
}

static const struct pw_stream_events stream_events = {
    PW_VERSION_STREAM_EVENTS,
    .state_changed = on_state_changed,
    .param_changed = on_param_changed,
    .process = on_process,
};

int beatdrop_pw_run_sink(uint32_t sample_rate,
                         uint32_t period_frames,
                         float initial_mvsc,
                         beatdrop_pw_audio_cb cb,
                         void *userdata)
{
    int argc = 0;
    pw_init(&argc, NULL);

    struct beatdrop_pw_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.cb = cb;
    ctx.userdata = userdata;
    ctx.sample_rate = sample_rate ? sample_rate : 48000;
    ctx.period_frames = period_frames ? period_frames : 256;
    ctx.mvsc = (isfinite(initial_mvsc) && initial_mvsc >= 0.0f && initial_mvsc <= 1.0f)
        ? initial_mvsc : 0.0f;

    ctx.channel_gain = ctx.mvsc * ctx.mvsc * ctx.mvsc;
    ctx.master_gain = ctx.soft_gain = 1.0f;

    /* Serialize callbacks on the main loop. IPC may reconnect or allocate. */
    ctx.loop = pw_main_loop_new(NULL);
    if (!ctx.loop) {
        pw_deinit();
        return -1;
    }

    pw_loop_add_signal(pw_main_loop_get_loop(ctx.loop), SIGINT, on_signal, &ctx);
    pw_loop_add_signal(pw_main_loop_get_loop(ctx.loop), SIGTERM, on_signal, &ctx);

    char latency_str[32];
    char rate_str[16];
    snprintf(latency_str, sizeof(latency_str), "%u/%u", ctx.period_frames, ctx.sample_rate);
    snprintf(rate_str, sizeof(rate_str), "%u", ctx.sample_rate);

    struct pw_properties *props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Playback",
        PW_KEY_MEDIA_ROLE, "Music",
        PW_KEY_MEDIA_CLASS, "Audio/Sink",
        PW_KEY_NODE_NAME, "beatdropd.speakers",
        PW_KEY_NODE_DESCRIPTION, "Built-in Speakers",
        PW_KEY_NODE_NICK, "Built-in Speakers",
        PW_KEY_DEVICE_ICON_NAME, "audio-speakers",
        PW_KEY_PRIORITY_SESSION, "1",
        PW_KEY_PRIORITY_DRIVER, "1000",
        PW_KEY_NODE_LATENCY, latency_str,
        PW_KEY_AUDIO_RATE, rate_str,
        PW_KEY_AUDIO_CHANNELS, "2",
        "audio.position", "FL,FR",
        NULL);

    ctx.stream = pw_stream_new_simple(
        pw_main_loop_get_loop(ctx.loop),
        "Built-in Speakers",
        props,
        &stream_events,
        &ctx);
    if (!ctx.stream) {
        pw_main_loop_destroy(ctx.loop);
        pw_deinit();
        return -2;
    }

    uint8_t pod_buf[1024];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(pod_buf, sizeof(pod_buf));
    struct spa_audio_info_raw info = SPA_AUDIO_INFO_RAW_INIT(
        .format = SPA_AUDIO_FORMAT_F32,
        .rate = ctx.sample_rate,
        .channels = 2,
        .position = { SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR });
    const struct spa_pod *params[1];
    params[0] = spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info);

    int ret = pw_stream_connect(
        ctx.stream,
        PW_DIRECTION_INPUT,
        PW_ID_ANY,
        PW_STREAM_FLAG_MAP_BUFFERS,
        params,
        1);
    if (ret < 0) {
        fprintf(stderr, "beatdropd-pw: pw_stream_connect failed: %d\n", ret);
        pw_stream_destroy(ctx.stream);
        pw_main_loop_destroy(ctx.loop);
        pw_deinit();
        return ret;
    }

    apply_controls(&ctx, true);
    if (!ctx.error)
        pw_main_loop_run(ctx.loop);

    pw_stream_destroy(ctx.stream);
    pw_main_loop_destroy(ctx.loop);
    pw_deinit();
    return ctx.error;
}
