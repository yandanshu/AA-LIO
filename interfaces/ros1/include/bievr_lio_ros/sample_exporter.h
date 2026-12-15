#ifndef BIEVR_LIO_ROS_SAMPLE_EXPORTER_H_
#define BIEVR_LIO_ROS_SAMPLE_EXPORTER_H_

// Decoupled offline training sample exporter (lives ONLY in ROS1 bag tool, keeping core
// bievr_lio free of libpng/libtiff dependencies).

#include <png.h>
#include <tiffio.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bievr_lio/pipeline.h"
#include "bievr_lio/tunnel/cross_section_grid.h"

namespace bievr_ros {

class SampleExporter {
 public:
  SampleExporter(const std::string& output_dir, const std::string& dataset,
                 const std::string& sequence, bool relative_to_first_frame = true)
      : dataset_(dataset), sequence_(sequence), root_(output_dir) {
    if (!relative_to_first_frame) time_origin_ = 0.0;
    std::filesystem::create_directories(root_ / "images");
    std::filesystem::create_directories(root_ / "annotations/images_for_anno");
    std::filesystem::create_directories(root_ / "manifests");
    manifest_.open(root_ / "manifests" / (dataset_ + "_" + sequence_ + ".csv"), std::ios::trunc);
    if (!manifest_) throw std::runtime_error("Cannot create sample manifest");
    manifest_ << "dataset,sequence,target_elapsed_s,actual_elapsed_s,stem,status\n";
  }

  void onFrame(const bievr::Pipeline::FrameObservation& obs) {
    double elapsed = obs.elapsed_s;
    if (!std::isfinite(time_origin_)) time_origin_ = elapsed;
    elapsed -= time_origin_;

    if (!obs.tunnel_active) {
      in_tunnel_ = false;
      return;
    }
    if (!in_tunnel_ ||
        (std::isfinite(obs.profile_interval_start_s) &&
         obs.profile_interval_start_s != interval_start_)) {
      in_tunnel_ = true;
      interval_start_ = obs.profile_interval_start_s;
      next_time_ =
          (std::isfinite(obs.profile_interval_start_s) ? obs.profile_interval_start_s : elapsed) +
          3.0;
    }
    while (elapsed > next_time_ + kMaxDelaySeconds) {
      record(next_time_, elapsed, "", "missed");
      next_time_ += 3.0;
    }
    if (elapsed < next_time_ || !obs.cross_section_grid) return;

    const double target = next_time_;
    std::ostringstream name;
    name << dataset_ << '_' << sequence_ << "_t" << std::setfill('0') << std::setw(6)
         << std::llround(target * 1000.0);
    const std::string stem = name.str();
    const auto tiff_path = root_ / "images" / (stem + ".tiff");
    const auto png_path = root_ / "annotations/images_for_anno" / (stem + "_1024x512.png");

    std::vector<bievr::RasterImage> pages;
    pages.reserve(bievr::tunnel::CrossSectionGrid::kChannels);
    for (int c = 0; c < bievr::tunnel::CrossSectionGrid::kChannels; ++c) {
      pages.push_back(bievr::tunnel::makeChannelImage(*obs.cross_section_grid, c));
    }
    writeTiff(tiff_path, pages);
    try {
      writePng(png_path, pages);
    } catch (...) {
      std::filesystem::remove(tiff_path);
      throw;
    }
    record(target, elapsed, stem, "saved");
    ++saved_;
    next_time_ += 3.0;
  }

  size_t saved() const { return saved_; }

 private:
  static constexpr double kMaxDelaySeconds = 0.3;
  std::string dataset_;
  std::string sequence_;
  std::filesystem::path root_;
  bool in_tunnel_ = false;
  double time_origin_ = std::numeric_limits<double>::quiet_NaN();
  double interval_start_ = std::numeric_limits<double>::quiet_NaN();
  double next_time_ = 0.0;
  size_t saved_ = 0;
  std::ofstream manifest_;

  void record(double target, double actual, const std::string& stem, const char* status) {
    manifest_ << dataset_ << ',' << sequence_ << ',' << std::fixed << std::setprecision(3)
              << target << ',' << actual << ',' << stem << ',' << status << '\n';
    manifest_.flush();
  }

  static void writeTiff(const std::filesystem::path& path,
                        const std::vector<bievr::RasterImage>& pages) {
    using Grid = bievr::tunnel::CrossSectionGrid;
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    if (!tif) throw std::runtime_error("Cannot open TIFF: " + path.string());
    try {
      for (size_t c = 0; c < pages.size(); ++c) {
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, Grid::kWidth);
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, Grid::kHeight);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 1);
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
        TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, Grid::kHeight);
        for (uint32_t row = 0; row < Grid::kHeight; ++row) {
          auto* pixels = const_cast<uint8_t*>(pages[c].data.data() + row * Grid::kWidth);
          if (TIFFWriteScanline(tif, pixels, row) < 0) {
            throw std::runtime_error("TIFF scanline write failed: " + path.string());
          }
        }
        if (c + 1 < pages.size() && TIFFWriteDirectory(tif) != 1) {
          throw std::runtime_error("TIFF directory write failed: " + path.string());
        }
      }
      TIFFClose(tif);
    } catch (...) {
      TIFFClose(tif);
      std::filesystem::remove(path);
      throw;
    }
  }

  static void writePng(const std::filesystem::path& path,
                       const std::vector<bievr::RasterImage>& pages) {
    using Grid = bievr::tunnel::CrossSectionGrid;
    constexpr int w = Grid::kWidth, h = Grid::kHeight;
    std::vector<uint8_t> rgb(w * h * 16 * 3);
    for (int row = 0; row < h; ++row) {
      for (int col = 0; col < w; ++col) {
        const size_t src = static_cast<size_t>(row) * w + col;
        const uint8_t occupied = pages[0].data[src];
        const uint8_t r = occupied ? pages[1].data[src] : 0;
        const uint8_t g = occupied ? pages[2].data[src] : 0;
        for (int dy = 0; dy < 4; ++dy) {
          for (int dx = 0; dx < 4; ++dx) {
            const size_t dst = ((row * 4 + dy) * w * 4 + col * 4 + dx) * 3;
            rgb[dst] = r;
            rgb[dst + 1] = g;
            rgb[dst + 2] = occupied;
          }
        }
      }
    }
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = w * 4;
    image.height = h * 4;
    image.format = PNG_FORMAT_RGB;
    if (!png_image_write_to_file(&image, path.c_str(), 0, rgb.data(), 0, nullptr)) {
      throw std::runtime_error("PNG write failed: " + path.string());
    }
  }
};

}  // namespace bievr_ros

#endif  // BIEVR_LIO_ROS_SAMPLE_EXPORTER_H_
