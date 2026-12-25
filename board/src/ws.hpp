// Minimal WebSocket server side (RFC 6455) for the engine: the page sends its camera pictures straight to the engine,
// without a relay. Binary messages only; ping is answered, close ends the connection; no extensions.
#pragma once
#include <sys/socket.h>

#include <cctype>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ws {

inline std::string sha1(const std::string& s) {  // raw 20-byte digest
  uint32_t h[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
  std::string m = s;
  const uint64_t bits = uint64_t(s.size()) * 8;
  m += char(0x80);
  while (m.size() % 64 != 56) m += char(0);
  for (int i = 7; i >= 0; i--) m += char((bits >> (8 * i)) & 0xff);
  auto rol = [](uint32_t x, int n) { return (x << n) | (x >> (32 - n)); };
  for (size_t o = 0; o < m.size(); o += 64) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++)
      w[i] = uint32_t(uint8_t(m[o + 4 * i])) << 24 | uint32_t(uint8_t(m[o + 4 * i + 1])) << 16 |
             uint32_t(uint8_t(m[o + 4 * i + 2])) << 8 | uint32_t(uint8_t(m[o + 4 * i + 3]));
    for (int i = 16; i < 80; i++) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
      uint32_t f, k;
      if (i < 20) f = (b & c) | (~b & d), k = 0x5A827999;
      else if (i < 40) f = b ^ c ^ d, k = 0x6ED9EBA1;
      else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8F1BBCDC;
      else f = b ^ c ^ d, k = 0xCA62C1D6;
      const uint32_t t = rol(a, 5) + f + e + k + w[i];
      e = d, d = c, c = rol(b, 30), b = a, a = t;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e;
  }
  std::string out;
  for (uint32_t x : h)
    for (int i = 3; i >= 0; i--) out += char((x >> (8 * i)) & 0xff);
  return out;
}

inline std::string base64(const std::string& s) {
  static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string o;
  size_t i = 0;
  for (; i + 2 < s.size(); i += 3) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16 | uint32_t(uint8_t(s[i + 1])) << 8 | uint8_t(s[i + 2]);
    o += T[v >> 18], o += T[(v >> 12) & 63], o += T[(v >> 6) & 63], o += T[v & 63];
  }
  if (i + 1 == s.size()) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16;
    o += T[v >> 18], o += T[(v >> 12) & 63], o += "==";
  } else if (i + 2 == s.size()) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16 | uint32_t(uint8_t(s[i + 1])) << 8;
    o += T[v >> 18], o += T[(v >> 12) & 63], o += T[(v >> 6) & 63], o += '=';
  }
  return o;
}

inline bool send_all(int fd, const void* p, size_t n) {
  for (size_t o = 0; o < n;) {
    const ssize_t r = ::send(fd, static_cast<const char*>(p) + o, n - o, MSG_NOSIGNAL);
    if (r <= 0) return false;
    o += size_t(r);
  }
  return true;
}
inline bool recv_all(int fd, void* p, size_t n) {
  for (size_t o = 0; o < n;) {
    const ssize_t r = ::recv(fd, static_cast<char*>(p) + o, n - o, 0);
    if (r <= 0) return false;
    o += size_t(r);
  }
  return true;
}

// Reads the HTTP upgrade request and answers it. False (after a 400 answer when it was HTTP) if it is not a WebSocket.
inline bool handshake(int fd) {
  std::string req;
  char c;
  while (req.size() < 8192 && req.find("\r\n\r\n") == std::string::npos) {
    if (::recv(fd, &c, 1, 0) != 1) return false;
    req += c;
  }
  std::string low = req;
  for (auto& ch : low) ch = char(std::tolower(uint8_t(ch)));
  const size_t k = low.find("\r\nsec-websocket-key:");
  if (k == std::string::npos) {
    const std::string bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    send_all(fd, bad.data(), bad.size());
    return false;
  }
  size_t a = k + 20;
  while (a < req.size() && req[a] == ' ') a++;
  const size_t b = req.find("\r\n", a);
  const std::string key = req.substr(a, b - a);
  const std::string ok = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
                         base64(sha1(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")) + "\r\n\r\n";
  return send_all(fd, ok.data(), ok.size());
}

// One frame header + payload parts, from the server (no mask).
inline bool send_frame(int fd, int opcode, const std::vector<std::pair<const void*, size_t>>& parts) {
  size_t n = 0;
  for (auto& p : parts) n += p.second;
  uint8_t h[10];
  size_t hn = 2;
  h[0] = uint8_t(0x80 | opcode);
  if (n < 126) {
    h[1] = uint8_t(n);
  } else if (n < 65536) {
    h[1] = 126, h[2] = uint8_t(n >> 8), h[3] = uint8_t(n), hn = 4;
  } else {
    h[1] = 127;
    for (int i = 0; i < 8; i++) h[2 + i] = uint8_t(uint64_t(n) >> (8 * (7 - i)));
    hn = 10;
  }
  if (!send_all(fd, h, hn)) return false;
  for (auto& p : parts)
    if (p.second && !send_all(fd, p.first, p.second)) return false;
  return true;
}

// Reads one whole message (fragments joined). Control frames: ping -> pong (through `pong`, which must take the send
// lock), close -> false. False also when the connection ends. Messages over `max` bytes throw.
template <class Pong>
bool read_message(int fd, std::vector<uint8_t>& out, size_t max, Pong pong) {
  out.clear();
  for (;;) {
    uint8_t h[2];
    if (!recv_all(fd, h, 2)) return false;
    const bool fin = h[0] & 0x80, masked = h[1] & 0x80;
    const int op = h[0] & 0x0f;
    uint64_t n = h[1] & 0x7f;
    if (n == 126) {
      uint8_t e[2];
      if (!recv_all(fd, e, 2)) return false;
      n = uint64_t(e[0]) << 8 | e[1];
    } else if (n == 127) {
      uint8_t e[8];
      if (!recv_all(fd, e, 8)) return false;
      n = 0;
      for (int i = 0; i < 8; i++) n = n << 8 | e[i];
    }
    uint8_t key[4] = {0, 0, 0, 0};
    if (masked && !recv_all(fd, key, 4)) return false;
    if (op >= 8) {  // control frame: at most 125 bytes
      if (n > 125) throw std::runtime_error("websocket: bad control frame");
      uint8_t p[125];
      if (!recv_all(fd, p, size_t(n))) return false;
      for (size_t i = 0; i < n; i++) p[i] ^= key[i & 3];
      if (op == 8) return false;
      if (op == 9) pong(p, size_t(n));
      continue;
    }
    if (out.size() + n > max) throw std::runtime_error("websocket: message too large");
    const size_t o = out.size();
    out.resize(o + size_t(n));
    if (!recv_all(fd, out.data() + o, size_t(n))) return false;
    if (masked) {
      uint8_t* p = out.data() + o;
      uint64_t k8;
      std::memcpy(&k8, key, 4);
      std::memcpy(reinterpret_cast<uint8_t*>(&k8) + 4, key, 4);
      size_t i = 0;
      for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        v ^= k8;
        std::memcpy(p + i, &v, 8);
      }
      for (; i < n; i++) p[i] ^= key[i & 3];
    }
    if (fin) return true;
  }
}

}  // namespace ws
