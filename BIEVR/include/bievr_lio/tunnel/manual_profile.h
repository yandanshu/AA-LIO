#ifndef BIEVR_LIO_TUNNEL_MANUAL_PROFILE_H_
#define BIEVR_LIO_TUNNEL_MANUAL_PROFILE_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bievr::tunnel {

inline std::string profileTrim(std::string s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

inline std::string profileSequence(std::string s) {
  s = profileTrim(s);
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

inline std::string sequenceFromBag(const std::filesystem::path& bag) {
  const auto stem = bag.stem().string();
  const std::string prefix = "Urban_Tunnel";
  if (stem.compare(0, prefix.size(), prefix) == 0) {
    const auto end = stem.find('_', prefix.size());
    return profileSequence(stem.substr(prefix.size(), end - prefix.size()));
  }
  return profileSequence(stem.substr(0, stem.find('_')));
}

inline std::filesystem::path manualProfilePath(const std::filesystem::path& bag) {
  auto dir = bag.parent_path();
  if (dir.filename() == "raw" || dir.filename() == "filtered") dir = dir.parent_path();
  if (dir.filename().string().compare(0, 12, "Urban_Tunnel") == 0) dir = dir.parent_path();
  return dir / "tunnel_profile.txt";
}

inline std::vector<std::pair<double, double>> readManualProfile(
    const std::filesystem::path& path, const std::string& sequence) {
  std::vector<std::pair<double, double>> intervals;
  if (!std::filesystem::exists(path)) return intervals;
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot read tunnel profile: " + path.string());
  std::string line;
  bool header = false;
  while (std::getline(input, line)) {
    line = profileTrim(line);
    if (line.empty() || line[0] == '#') continue;
    if (!header) {
      if (line != "sequence,start(s),end(s)")
        throw std::runtime_error("Invalid tunnel profile header: " + path.string());
      header = true;
      continue;
    }
    std::istringstream row(line);
    std::string seq, a, b, extra;
    if (!std::getline(row, seq, ',') || !std::getline(row, a, ',') || !std::getline(row, b, ',') ||
        std::getline(row, extra, ',')) {
      throw std::runtime_error("Invalid tunnel profile row: " + line);
    }
    a = profileTrim(a);
    b = profileTrim(b);
    size_t na = 0, nb = 0;
    const double start = std::stod(a, &na);
    const double end = std::stod(b, &nb);
    if (na != a.size() || nb != b.size() || !std::isfinite(start) || !std::isfinite(end) ||
        start < 0.0 || end <= start) {
      throw std::runtime_error("Invalid tunnel interval: " + line);
    }
    if (profileSequence(seq) == profileSequence(sequence)) {
      intervals.emplace_back(start, end);
    }
  }
  if (!header) throw std::runtime_error("Empty tunnel profile: " + path.string());
  std::sort(intervals.begin(), intervals.end());
  for (size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i].first < intervals[i - 1].second)
      throw std::runtime_error("Overlapping tunnel intervals: " + sequence);
  }
  return intervals;
}

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_MANUAL_PROFILE_H_
