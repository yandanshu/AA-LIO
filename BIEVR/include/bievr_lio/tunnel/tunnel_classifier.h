#ifndef BIEVR_LIO_TUNNEL_CLASSIFIER_H_
#define BIEVR_LIO_TUNNEL_CLASSIFIER_H_

#include <memory>
#include <string>
#include <vector>

#include "bievr_lio/common.h"

namespace bievr::tunnel {

// Converts the classifier tensor [2, 32, 256] to an RViz-compatible RGB image:
// red is zero, green is the log-range channel, and blue is the occupancy channel.
RasterImage makeInputVisualization(const std::vector<float>& input);

// ONNX single-scan tunnel classifier: projects scan to [1, 2, 32, 256] (log-range + occupancy)
// and predicts tunnel probability in [0, 1].
class TunnelClassifier {
 public:
  explicit TunnelClassifier(const std::string& model_path);
  ~TunnelClassifier();

  double predict(const StampedIntensityPointcloud& scan, double max_range_m) const;
  double predict(const StampedIntensityPointcloud& scan, double max_range_m,
                 RasterImage* input_visualization) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bievr::tunnel

#endif  // BIEVR_LIO_TUNNEL_CLASSIFIER_H_
