#pragma once

// Single producer/consumer, bounded live handoff. Independently locked slots
// let publication proceed while the reader copies another frame. Every lock
// attempt is nonblocking; a full buffer replaces its oldest unlocked frame.
// Linux OFD locks are released even if an optional worker crashes or is killed.
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace squeakview {
constexpr uint64_t LIVE_MAGIC = 0x53514c4956450002ULL;
constexpr size_t LIVE_SLOTS = 4;
constexpr size_t LIVE_METADATA_CAPACITY = 65536;
constexpr size_t LIVE_HEADER_CAPACITY = 4096;
constexpr size_t LIVE_MAX_PIXELS = 64 * 1024 * 1024;
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr), "Live control words must be lock-free");
struct LiveControl { uint64_t magic, sequence, closed, slots, stride;
  // Advisory reader watermark in the reserved header; never used for flow control.
  uint64_t read_sequence, reader_ready; };
struct LiveHeader {
  uint64_t magic, sequence, closed, width, height, pts, duration, pixels, metadata;
};
struct LiveFrame {
  LiveHeader header{};
  std::vector<uint8_t> pixels;
  std::string metadata;
};
enum class LivePublishResult { published, busy, invalid, error };

inline size_t live_slot_stride(size_t pixels) {
  if (!pixels || pixels > LIVE_MAX_PIXELS) throw std::runtime_error("invalid live frame capacity");
  return (LIVE_HEADER_CAPACITY + LIVE_METADATA_CAPACITY + pixels + 63) & ~size_t(63);
}
// Used by native harnesses; Python provisions the same v2 layout before launch.
inline void initialize_live_mailbox(int fd, size_t pixels) {
  const size_t stride = live_slot_stride(pixels);
  const LiveControl control{LIVE_MAGIC, 0, 0, LIVE_SLOTS, stride, 0, 0};
  if (posix_fallocate(fd, 0, LIVE_HEADER_CAPACITY + LIVE_SLOTS * stride) ||
      pwrite(fd, &control, sizeof(control), 0) != static_cast<ssize_t>(sizeof(control)))
    throw std::runtime_error("cannot preallocate live frame buffer");
}

class LiveMailbox {
  int fd_ = -1;
  uint8_t* data_ = nullptr;
  size_t size_ = 0, stride_ = 0;
  LiveControl* control_ = nullptr;
  size_t offset(size_t slot) const { return LIVE_HEADER_CAPACITY + slot * stride_; }
  uint64_t* stamp(size_t slot) const { return reinterpret_cast<uint64_t*>(data_ + offset(slot)); }
  bool lock(size_t slot, short type) {
    struct flock request{};
    request.l_type = type;
    request.l_whence = SEEK_SET;
    request.l_start = static_cast<off_t>(offset(slot));
    request.l_len = 1;
    return fcntl(fd_, F_OFD_SETLK, &request) == 0;
  }
  auto ordered_slots() const {
    std::array<std::pair<uint64_t, size_t>, LIVE_SLOTS> slots{};
    for (size_t i = 0; i < LIVE_SLOTS; ++i)
      slots[i] = {__atomic_load_n(stamp(i), __ATOMIC_ACQUIRE), i};
    std::sort(slots.begin(), slots.end());
    return slots;
  }
public:
  explicit LiveMailbox(const char* path) {
    fd_ = ::open(path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    struct stat info{};
    LiveControl control{};
    if (fd_ < 0 || fstat(fd_, &info) || !S_ISREG(info.st_mode) ||
        pread(fd_, &control, sizeof(control), 0) != static_cast<ssize_t>(sizeof(control)) ||
        control.magic != LIVE_MAGIC || control.slots != LIVE_SLOTS ||
        control.stride < live_slot_stride(1) || control.stride > live_slot_stride(LIVE_MAX_PIXELS) ||
        control.stride % 64 || info.st_size != static_cast<off_t>(LIVE_HEADER_CAPACITY + LIVE_SLOTS * control.stride)) {
      if (fd_ >= 0) ::close(fd_);
      throw std::runtime_error("invalid live v2 buffer; rebuild native components and restart SqueakView");
    }
    size_ = static_cast<size_t>(info.st_size);
    stride_ = control.stride;
    void* mapped = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (mapped == MAP_FAILED) {
      ::close(fd_);
      throw std::runtime_error("cannot map live frame buffer");
    }
    data_ = static_cast<uint8_t*>(mapped);
    control_ = reinterpret_cast<LiveControl*>(data_);
  }
  ~LiveMailbox() { munmap(data_, size_); ::close(fd_); }
  LiveMailbox(const LiveMailbox&) = delete;
  LiveMailbox& operator=(const LiveMailbox&) = delete;
  LivePublishResult publish_result(const uint8_t* pixels, size_t bytes, const std::string& metadata,
               uint64_t width, uint64_t height, uint64_t pts, uint64_t duration) {
    if (!width || !height || width > 8192 || height > 8192 || width * height != bytes ||
        bytes > stride_ - LIVE_HEADER_CAPACITY - LIVE_METADATA_CAPACITY ||
        metadata.size() > LIVE_METADATA_CAPACITY ||
        __atomic_load_n(&control_->closed, __ATOMIC_ACQUIRE)) return LivePublishResult::invalid;
    for (const auto& candidate : ordered_slots()) {
      const size_t slot = candidate.second;
      if (!lock(slot, F_WRLCK)) {
        if (errno == EAGAIN || errno == EACCES) continue;
        return LivePublishResult::error;
      }
      const uint64_t sequence = __atomic_load_n(&control_->sequence, __ATOMIC_RELAXED) + 1;
      const LiveHeader header{LIVE_MAGIC, sequence, 0, width, height, pts, duration,
                             static_cast<uint64_t>(bytes), static_cast<uint64_t>(metadata.size())};
      auto* base = data_ + offset(slot);
      std::memcpy(base + LIVE_HEADER_CAPACITY, metadata.data(), metadata.size());
      std::memcpy(base + LIVE_HEADER_CAPACITY + LIVE_METADATA_CAPACITY, pixels, bytes);
      std::memcpy(base + 64, &header, sizeof(header));
      __atomic_store_n(stamp(slot), sequence, __ATOMIC_RELEASE);
      lock(slot, F_UNLCK);
      __atomic_store_n(&control_->sequence, sequence, __ATOMIC_RELEASE);
      return LivePublishResult::published;
    }
    return LivePublishResult::busy;
  }
  bool publish(const uint8_t* pixels, size_t bytes, const std::string& metadata,
               uint64_t width, uint64_t height, uint64_t pts, uint64_t duration) {
    return publish_result(pixels, bytes, metadata, width, height, pts, duration) == LivePublishResult::published;
  }
  bool read(uint64_t previous, LiveFrame& frame, bool& closed) {
    closed = false;
    __atomic_store_n(&control_->read_sequence, previous, __ATOMIC_RELEASE);
    __atomic_store_n(&control_->reader_ready, uint64_t(1), __ATOMIC_RELEASE);
    const bool finishing = __atomic_load_n(&control_->closed, __ATOMIC_ACQUIRE);
    bool pending = false;
    for (const auto& candidate : ordered_slots()) {
      if (candidate.first <= previous) continue;
      pending = true;
      const size_t slot = candidate.second;
      if (!lock(slot, F_RDLCK)) continue;
      // The single producer may have replaced this slot since the snapshot.
      // Reconsider on a later read instead of jumping ahead of older frames.
      if (__atomic_load_n(stamp(slot), __ATOMIC_ACQUIRE) != candidate.first) {
        lock(slot, F_UNLCK); continue;
      }
      LiveHeader header{};
      auto* base = data_ + offset(slot);
      std::memcpy(&header, base + 64, sizeof(header));
      const bool valid = header.magic == LIVE_MAGIC && header.sequence == candidate.first &&
          header.width && header.height && header.width <= 8192 && header.height <= 8192 &&
          header.pixels == header.width * header.height && header.metadata <= LIVE_METADATA_CAPACITY &&
          header.pixels <= stride_ - LIVE_HEADER_CAPACITY - LIVE_METADATA_CAPACITY;
      try {
        if (valid) {
          frame.header = header;
          frame.metadata.assign(reinterpret_cast<char*>(base + LIVE_HEADER_CAPACITY), header.metadata);
          const auto* begin = base + LIVE_HEADER_CAPACITY + LIVE_METADATA_CAPACITY;
          frame.pixels.assign(begin, begin + header.pixels);
        }
      } catch (...) { lock(slot, F_UNLCK); throw; }
      lock(slot, F_UNLCK);
      if (valid) __atomic_store_n(&control_->read_sequence, header.sequence, __ATOMIC_RELEASE);
      return valid;
    }
    // Closing never waits for a reader lock. Drain retained frames before EOS.
    closed = !pending && finishing;
    return false;
  }
  void finish() { __atomic_store_n(&control_->closed, uint64_t(1), __ATOMIC_RELEASE); }
};
}  // namespace squeakview
