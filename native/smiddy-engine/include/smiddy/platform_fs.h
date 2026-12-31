#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace smiddy {

// Lightweight cross-platform read-only file mapping (POSIX mmap / Win32 CreateFileMappingW).
// Non-copyable, movable. Zero external dependencies.
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile() { close(); }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  MappedFile(MappedFile&& other) noexcept { move_from(other); }
  MappedFile& operator=(MappedFile&& other) noexcept {
    if (this != &other) {
      close();
      move_from(other);
    }
    return *this;
  }

  bool open(const std::string& path, std::string* err = nullptr) {
    close();
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
      if (err) *err = "failed to convert UTF-8 path to UTF-16";
      return false;
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    file_handle_ = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (file_handle_ == INVALID_HANDLE_VALUE) {
      if (err) *err = "CreateFileW failed for " + path;
      return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(file_handle_, &li) || li.QuadPart <= 0) {
      if (err) *err = "GetFileSizeEx failed or empty file: " + path;
      close();
      return false;
    }
    size_ = static_cast<size_t>(li.QuadPart);
    mapping_handle_ = CreateFileMappingW(file_handle_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping_handle_) {
      if (err) *err = "CreateFileMappingW failed for " + path;
      close();
      return false;
    }
    void* ptr = MapViewOfFile(mapping_handle_, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
      if (err) *err = "MapViewOfFile failed for " + path;
      close();
      return false;
    }
    data_ = static_cast<const uint8_t*>(ptr);
    path_ = path;
    return true;
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      if (err) *err = "open() failed for " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
      if (err) *err = "fstat() failed or empty file: " + path;
      close();
      return false;
    }
    size_ = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
      if (err) *err = "mmap() failed for " + path;
      close();
      return false;
    }
    data_ = static_cast<const uint8_t*>(ptr);
    path_ = path;
    return true;
#endif
  }

  void close() noexcept {
#ifdef _WIN32
    if (data_) {
      UnmapViewOfFile(data_);
      data_ = nullptr;
    }
    if (mapping_handle_) {
      CloseHandle(mapping_handle_);
      mapping_handle_ = nullptr;
    }
    if (file_handle_ != INVALID_HANDLE_VALUE) {
      CloseHandle(file_handle_);
      file_handle_ = INVALID_HANDLE_VALUE;
    }
#else
    if (data_) {
      ::munmap(const_cast<uint8_t*>(data_), size_);
      data_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
    size_ = 0;
    path_.clear();
  }

  bool is_open() const noexcept { return data_ != nullptr; }
  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  const std::string& path() const noexcept { return path_; }

 private:
  void move_from(MappedFile& other) noexcept {
    data_ = other.data_;
    size_ = other.size_;
    path_ = std::move(other.path_);
    other.data_ = nullptr;
    other.size_ = 0;
    other.path_.clear();
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = INVALID_HANDLE_VALUE;
    other.mapping_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
  }

  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  std::string path_;
#ifdef _WIN32
  HANDLE file_handle_ = INVALID_HANDLE_VALUE;
  HANDLE mapping_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace smiddy
