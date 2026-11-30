// Fault tests for the production bounded, nonblocking cross-process handoff.
#include "../src/live_mailbox.hpp"
#include <cassert>
#include <chrono>
#include <csignal>
#include <sys/wait.h>

struct File {
  char path[64] = "/tmp/squeakview-mailbox-test-XXXXXX";
  explicit File(size_t pixels = 4) {
    int fd = mkstemp(path); assert(fd >= 0);
    squeakview::initialize_live_mailbox(fd, pixels); close(fd);
  }
  ~File() { unlink(path); }
};

static pid_t locked_reader(const char* path, off_t start, off_t length) {
  int ready[2]; assert(pipe(ready) == 0);
  pid_t child = fork(); assert(child >= 0);
  if (!child) {
    close(ready[0]);
    int fd = open(path, O_RDWR);
    struct flock lock{}; lock.l_type = F_RDLCK; lock.l_whence = SEEK_SET;
    lock.l_start = start; lock.l_len = length;
    if (fd < 0 || fcntl(fd, F_OFD_SETLK, &lock)) _exit(2);
    if (write(ready[1], "1", 1) != 1) _exit(3);
    while (true) pause();
  }
  close(ready[1]); char ack = 0;
  assert(read(ready[0], &ack, 1) == 1 && ack == '1'); close(ready[0]);
  return child;
}
static void kill_reader(pid_t child) {
  assert(kill(child, SIGKILL) == 0);
  int status; assert(waitpid(child, &status, 0) == child && WIFSIGNALED(status));
}

int main() {
  uint8_t pixels[] = {1, 2, 3, 4};
  {
    File file;
    squeakview::LiveMailbox writer(file.path), reader(file.path);
    assert(writer.publish(pixels, 4, "{\"source_sequence_index\":0}", 2, 2, 123, 33));
    squeakview::LiveFrame frame; bool closed = false;
    assert(reader.read(0, frame, closed));
    int diagnostic_fd = open(file.path, O_RDONLY);
    squeakview::LiveControl diagnostic{};
    assert(pread(diagnostic_fd, &diagnostic, sizeof(diagnostic), 0) == sizeof(diagnostic));
    close(diagnostic_fd);
    assert(diagnostic.reader_ready == 1 && diagnostic.read_sequence == frame.header.sequence);
    assert(!closed && frame.header.pts == 123 && frame.header.duration == 33);
    assert(frame.pixels == std::vector<uint8_t>({1, 2, 3, 4}));
    assert(frame.metadata == "{\"source_sequence_index\":0}");
    assert(!reader.read(frame.header.sequence, frame, closed));
    assert(writer.publish_result(pixels, 5, "bad geometry", 2, 2, 999, 33) == squeakview::LivePublishResult::invalid);
    assert(!writer.publish(pixels, 4, std::string(65537, 'x'), 2, 2, 999, 33));
    writer.finish();
    assert(!reader.read(frame.header.sequence, frame, closed) && closed);
    assert(!writer.publish(pixels, 4, "after close", 2, 2, 999, 33));
  }
  {
    // A brief stall retains all four frames, rather than only the latest one.
    File file;
    squeakview::LiveMailbox writer(file.path), reader(file.path);
    for (unsigned i = 1; i <= 4; ++i)
      assert(writer.publish(pixels, 4, std::to_string(i), 2, 2, i*33, 33));
    writer.finish();
    squeakview::LiveFrame frame; bool closed = false; uint64_t previous = 0;
    for (unsigned i = 1; i <= 4; ++i) {
      assert(reader.read(previous, frame, closed));
      assert(frame.header.sequence == i && frame.header.pts == i*33 && frame.metadata == std::to_string(i));
      previous = frame.header.sequence;
    }
    assert(!reader.read(previous, frame, closed) && closed);
  }
  {
    // Sustained overload remains bounded and retains the newest four in order.
    File file;
    squeakview::LiveMailbox writer(file.path), reader(file.path);
    for (unsigned i = 1; i <= 8; ++i)
      assert(writer.publish(pixels, 4, std::to_string(i), 2, 2, i*33, 33));
    squeakview::LiveFrame frame; bool closed = false; uint64_t previous = 0;
    for (unsigned i = 5; i <= 8; ++i) {
      assert(reader.read(previous, frame, closed));
      assert(frame.header.sequence == i && frame.metadata == std::to_string(i));
      previous = frame.header.sequence;
    }
  }
  {
    // Reproduce the overnight run's cause: a reader holds one slot throughout
    // publication. Other slots must remain writable, even if that reader dies.
    File file;
    squeakview::LiveMailbox writer(file.path);
    auto child = locked_reader(file.path, squeakview::LIVE_HEADER_CAPACITY, 1);
    auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i)
      assert(writer.publish_result(pixels, 4, "while reader is stalled", 2, 2, i*33, 33) == squeakview::LivePublishResult::published);
    assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(1));
    kill_reader(child);
    assert(writer.publish(pixels, 4, "after crash", 2, 2, 99999, 33));
  }
  {
    // Even an abnormal reader locking the entire file must never block capture.
    File file;
    squeakview::LiveMailbox writer(file.path), reader(file.path);
    auto child = locked_reader(file.path, 0, 0);
    auto started = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i)
      assert(writer.publish_result(pixels, 4, "blocked", 2, 2, 0, 33) == squeakview::LivePublishResult::busy);
    assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(1));
    writer.finish();
    squeakview::LiveFrame frame; bool closed = false;
    assert(!reader.read(0, frame, closed) && closed);
    kill_reader(child);
  }
  {
    // Concurrent slot reuse must never mix a frame's pixels, metadata and PTS.
    File file(32768);
    squeakview::LiveMailbox writer(file.path);
    const auto child = fork(); assert(child >= 0);
    if (!child) {
      squeakview::LiveMailbox reader(file.path);
      squeakview::LiveFrame frame; bool closed = false; uint64_t previous = 0, count = 0;
      while (!closed) {
        if (reader.read(previous, frame, closed)) {
          assert(frame.header.sequence > previous);
          previous = frame.header.sequence;
          assert(frame.header.pts == previous*33 && frame.metadata == std::to_string(previous));
          for (auto pixel : frame.pixels) assert(pixel == static_cast<uint8_t>(previous));
          ++count;
        }
      }
      _exit(count && previous == 2000 ? 0 : 1);
    }
    std::vector<uint8_t> image(32768);
    for (uint64_t i = 1; i <= 2000; ++i) {
      std::fill(image.begin(), image.end(), static_cast<uint8_t>(i));
      assert(writer.publish(image.data(), image.size(), std::to_string(i), 256, 128, i*33, 33));
    }
    writer.finish();
    int status; assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  }
  {
    File file;
    int fd = open(file.path, O_RDWR); uint64_t old_magic = 0x53514c4956450001ULL;
    assert(pwrite(fd, &old_magic, sizeof(old_magic), 0) == sizeof(old_magic)); close(fd);
    bool rejected = false;
    try { squeakview::LiveMailbox old(file.path); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
  }
}
