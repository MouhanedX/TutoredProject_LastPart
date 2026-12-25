// Video file reading on the board: FFmpeg demuxing + H.264 decoding on several threads.
#pragma once
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#include <stdexcept>
#include <string>

class VideoFile {
 public:
  explicit VideoFile(const std::string& path, int threads = 4) {
    if (avformat_open_input(&fmt_, path.c_str(), nullptr, nullptr) < 0) throw std::runtime_error("cannot open " + path);
    if (avformat_find_stream_info(fmt_, nullptr) < 0) throw std::runtime_error("no stream information in " + path);
    vs_ = av_find_best_stream(fmt_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (vs_ < 0) throw std::runtime_error("no video stream in " + path);
    AVStream* st = fmt_->streams[vs_];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) throw std::runtime_error("no decoder for this video codec");
    ctx_ = avcodec_alloc_context3(codec);
    avcodec_parameters_to_context(ctx_, st->codecpar);
    ctx_->thread_count = threads;
    ctx_->thread_type = FF_THREAD_FRAME | FF_THREAD_SLICE;
    if (avcodec_open2(ctx_, codec, nullptr) < 0) throw std::runtime_error("cannot open the video decoder");
    tb_ = av_q2d(st->time_base);
    AVRational r = st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
    fps = r.num ? av_q2d(r) : 30;
    width = st->codecpar->width;
    height = st->codecpar->height;
    duration = fmt_->duration > 0 ? fmt_->duration / double(AV_TIME_BASE) : 0;
    codec_name = codec->name;
    pkt_ = av_packet_alloc();
    frame_ = av_frame_alloc();
  }
  ~VideoFile() {
    av_frame_free(&frame_);
    av_packet_free(&pkt_);
    avcodec_free_context(&ctx_);
    avformat_close_input(&fmt_);
  }
  VideoFile(const VideoFile&) = delete;
  VideoFile& operator=(const VideoFile&) = delete;

  // Next decoded frame (a new reference the caller frees with av_frame_free) and its time in seconds; nullptr at the end.
  AVFrame* next(double& t) {
    for (;;) {
      int r = avcodec_receive_frame(ctx_, frame_);
      if (r == 0) {
        int64_t pts = frame_->best_effort_timestamp;
        t = pts == AV_NOPTS_VALUE ? -1 : pts * tb_;
        AVFrame* out = av_frame_clone(frame_);
        av_frame_unref(frame_);
        return out;
      }
      if (r == AVERROR_EOF) return nullptr;
      if (r != AVERROR(EAGAIN)) throw std::runtime_error("video decoding failed");
      if (eof_) continue;
      if (av_read_frame(fmt_, pkt_) < 0) {  // end of file: drain the decoder
        eof_ = true;
        avcodec_send_packet(ctx_, nullptr);
        continue;
      }
      if (pkt_->stream_index == vs_) avcodec_send_packet(ctx_, pkt_);
      av_packet_unref(pkt_);
    }
  }

  // When on, the decoder skips frames no other frame refers to (most B-frames): much less work when the analysis
  // must skip frames anyway. Those frames are then simply missing from next().
  void discard_nonref(bool on) { ctx_->skip_frame = on ? AVDISCARD_NONREF : AVDISCARD_DEFAULT; }

  // Go to the key frame at or before t; next() then returns frames from there (the caller skips those before t).
  void seek(double t) {
    av_seek_frame(fmt_, vs_, int64_t(t / tb_), AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(ctx_);
    eof_ = false;
  }

  double fps = 30, duration = 0;
  int width = 0, height = 0;
  std::string codec_name;

 private:
  AVFormatContext* fmt_ = nullptr;
  AVCodecContext* ctx_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVFrame* frame_ = nullptr;
  int vs_ = -1;
  double tb_ = 0;
  bool eof_ = false;
};
