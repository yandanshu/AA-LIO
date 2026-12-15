#ifndef BIEVR_LIO_TUNNEL_SWITCH_H_
#define BIEVR_LIO_TUNNEL_SWITCH_H_

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bievr_lio/common.h"
#include "bievr_lio/log++.h"
#include "bievr_lio/tunnel/tunnel_classifier.h"

namespace bievr::tunnel {

// Encapsulates tunnel entry/exit switching (learned classifier with hysteresis or manual profile).
class TunnelSwitch {
 public:
  struct Config {
    std::string mode = "classifier";  // "classifier" | "profile"
    std::string model_path;
    double enter_probability = 0.7;
    double exit_probability = 0.3;
    int confirmation_frames = 3;
    double time_origin_s = 0.0;
    std::vector<std::pair<double, double>> intervals_s;
  };

  struct State {
    bool active = false;
    bool changed = false;
    double probability = std::numeric_limits<double>::quiet_NaN();
    double profile_interval_start_s = std::numeric_limits<double>::quiet_NaN();
  };

  explicit TunnelSwitch(Config config) : config_(std::move(config)) {
    if (config_.mode == "classifier" && !config_.model_path.empty()) {
      classifier_ = std::make_unique<TunnelClassifier>(config_.model_path);
      LOG(I, "Tunnel classifier model: " << config_.model_path);
    }
  }

  State update(const StampedIntensityPointcloud& scan_L, double scan_end_time_s,
               double max_range_m, RasterImage* classifier_input = nullptr) {
    State out;
    out.active = active_;
    out.changed = false;

    if (config_.mode == "profile") {
      const double elapsed_s = scan_end_time_s - config_.time_origin_s;
      bool in_profile = false;
      for (const auto& interval : config_.intervals_s) {
        if (elapsed_s >= interval.first && elapsed_s < interval.second) {
          in_profile = true;
          out.profile_interval_start_s = interval.first;
          break;
        }
      }
      if (in_profile != active_) {
        active_ = in_profile;
        out.active = active_;
        out.changed = true;
        LOG(I, "Tunnel profile switched to " << active_ << " at elapsed " << elapsed_s << " s");
      }
      return out;
    }

    if (config_.mode == "classifier" && classifier_) {
      out.probability = classifier_->predict(scan_L, max_range_m, classifier_input);
      const bool wants_change = active_ ? (out.probability <= config_.exit_probability)
                                        : (out.probability >= config_.enter_probability);
      pending_frames_ = wants_change ? pending_frames_ + 1 : 0;
      if (pending_frames_ >= config_.confirmation_frames) {
        active_ = !active_;
        pending_frames_ = 0;
        out.active = active_;
        out.changed = true;
        LOG(I, "Tunnel classifier switched to " << active_ << " (p=" << out.probability
                                                << ") at t=" << scan_end_time_s);
      }
    }
    return out;
  }

  bool active() const { return active_; }
  const std::string& mode() const { return config_.mode; }
  double timeOriginS() const { return config_.time_origin_s; }

 private:
  Config config_;
  std::unique_ptr<TunnelClassifier> classifier_;
  bool active_ = false;
  int pending_frames_ = 0;
};

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_SWITCH_H_
