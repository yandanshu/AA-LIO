#ifndef BIEVR_LIO_BIEVR_MAP_H_
#define BIEVR_LIO_BIEVR_MAP_H_

#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

#include <list>

#include "bievr_lio/common.h"
#include "unordered_dense/unordered_dense.h"

namespace bievr {

// Point as it is integrated into a voxel: xyz, range (row 3) and filtered intensity (row 4).
using MapPoint = Eigen::Matrix<double, 5, 1>;

struct Voxel {
  bool observed_{false};  // We consider a voxel observed if we have seen enough points inside it
  Transform T_C_W_ = Transform::Identity();
  Transform T_O_W_ = Transform::Identity();
  Eigen::MatrixXf bump_img_;
  Eigen::MatrixXf bump_smoothed_;
  Eigen::MatrixXf bump_weights_;
  // Intensity map: pixel-wise weighted mean of the filtered point intensities, stored in the same
  // image plane as the bump image. Pixels are valid where intensity_weights_ > 0. Only allocated
  // if the map stores intensities.
  Eigen::MatrixXf intensity_img_;
  Eigen::MatrixXf intensity_smoothed_;
  Eigen::MatrixXf intensity_weights_;
  // Sum of the gradient magnitudes of the intensity map along the image axes u and v, which
  // quantifies the intensity information along these directions.
  Eigen::Vector2d intensity_info_ = Eigen::Vector2d::Zero();
  M3 outer_sum_ = Eigen::Matrix3d::Zero();
  V3 sum_ = Eigen::Vector3d::Zero();
  size_t num_points_{0};
  double mean_img_dist_{0.0};
  // Raw points accumulated while the voxel is not yet observed (no normal yet, so they cannot be
  // projected into a bump image). Cleared once the voxel becomes observed.
  std::vector<MapPoint> pending_points_;
};

class BIEVRMap {
 public:
  struct Config {
    size_t max_size{10000000};  // maximum number of voxels to store
    double voxel_size{0.5};     // voxel side length
    double px_size{0.05};       // size of bump image pixels
    bool weighted = false;      // use range weighted update for bump image
    bool smooth = false;        // apply gaussian smoothing to bump image
    double norm_tol_deg{3.0};   // if normal changes more than this, reproject bump image
    // store a voxel-wise intensity map next to the bump image
    bool intensity = false;
    // apply gaussian smoothing to the intensity map
    bool smooth_intensity = true;
    // Sliding local-cube cropping for long trajectories (e.g. long tunnels)
    bool local_cube_enabled = false;
    double local_cube_size_m = 400.0;
    double local_cube_trigger_margin_m = 150.0;
  };

  struct CropStats {
    bool moved = false;
    size_t removed_voxels = 0;
    size_t voxel_count = 0;
  };

  explicit BIEVRMap(Config config);

  CropStats cropAround(const Point& center_W);

  // Integrates a cloud given in the map frame. `ranges` weights the pixel updates, `intensities`
  // holds the filtered point intensities for the intensity map (kInvalidIntensity where missing).
  bool integratePoints(const Pointcloud& input_cloud, const std::vector<double>* ranges = nullptr,
                       const IntensityView* intensities = nullptr);

  inline size_t hashIndex(const Point& point) const {
    Eigen::Vector3i voxel_idx = (point * inv_voxel_size_).array().floor().cast<int>();

    return hashIndexVoxel(voxel_idx);
  }
  size_t size() const { return map_.size(); }
  Eigen::Vector3i getVoxelIdx(const Point& point) const;
  const Voxel* getVoxel(const size_t hash_idx) const;
  bool nearestVoxel(const Point& point, size_t& result) const;

  // Calls func(const Voxel&) for every observed voxel.
  template <typename Func>
  void forEachVoxel(Func&& func) const {
    for (const auto& entry : map_) {
      if (entry.second.voxel.observed_) func(entry.second.voxel);
    }
  }

  const double& voxel_size = config_.voxel_size;
  const double& pixel_size = config_.px_size;
  const double& inv_px_size = inv_px_size_;

 private:
  struct ImageBounds {
    int width;
    int height;
    double u_min;
    double v_min;
  };

  // Voxel update / bump-image pipeline, in the order integratePoints invokes them.
  bool updateNormal(Voxel& voxel);

  bool updateBumpImage(const std::vector<MapPoint>& points, Voxel& voxel, bool normal_change);

  ImageBounds computeImageSize(const Voxel& voxel, const Point& reference_point) const;

  void reprojectImage(Voxel& voxel, const ImageBounds& bounds, Eigen::MatrixXi& changed);

  void integratePoints(const std::vector<MapPoint>& points, Voxel& voxel,
                       Eigen::MatrixXi& changed);

  void dilateMask(const Eigen::MatrixXi& changed, const Eigen::MatrixXf& weights,
                  Eigen::MatrixXi& changed_dilated);

  void maskedGaussianSmooth(const Eigen::MatrixXf& image, const Eigen::MatrixXf& weights,
                            const Eigen::MatrixXi& changed, Eigen::MatrixXf& image_smooth);

  void computeScore(Voxel& voxel);

  void computeIntensityInfo(Voxel& voxel);

  // Geometry helper.
  Eigen::Vector3d getVoxelOrigin(const Point& point) const;

  Eigen::MatrixXf gauss_kernel_;
  Config config_;
  double inv_voxel_size_{1.0};
  double inv_px_size_{0.05};            // inv size of bump image
  double norm_tol_rad_{3.0};            // if normal changes more than this, update bump image
  static constexpr int kNMinValid = 4;  // minimum points for a valid voxel

  struct TileKey {
    int x = 0;
    int y = 0;
    int z = 0;
    bool operator==(const TileKey& other) const {
      return x == other.x && y == other.y && z == other.z;
    }
  };
  struct TileKeyHash {
    size_t operator()(const TileKey& k) const {
      return hashIndexVoxel(Eigen::Vector3i(k.x, k.y, k.z));
    }
  };

  TileKey tileForPoint(const Point& point) const;
  bool insideCube(const TileKey& tile, const TileKey& minimum, int tiles_per_side) const;
  void eraseVoxel(size_t hash);

  static constexpr double kTileSizeM = 10.0;

  struct VoxelEntry {
    Voxel voxel;
    std::list<size_t>::iterator lru_it;  // iterator into voxels_cache_
    TileKey tile;
    size_t tile_slot = 0;
  };
  ankerl::unordered_dense::map<size_t, VoxelEntry> map_;
  ankerl::unordered_dense::map<TileKey, std::vector<size_t>, TileKeyHash> tiles_;
  std::list<size_t> voxels_cache_;
  bool local_cube_initialized_ = false;
  TileKey local_cube_min_;
  int local_cube_tiles_per_side_ = 0;

  Eigen::MatrixXd corner_offsets_;
  std::vector<Point> neighbor_offsets_;
};

using VoxelPtr = std::shared_ptr<Voxel>;
using ConstVoxelPtr = std::shared_ptr<const Voxel>;

}  // namespace bievr
#endif  // BIEVR_LIO_BIEVR_MAP_H_