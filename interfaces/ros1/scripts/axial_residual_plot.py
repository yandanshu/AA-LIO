#!/usr/bin/env python3
"""RViz image of existing optimizer counts; plotting stays outside the SLAM thread."""
import threading
import time
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


class ResidualPlot:
    def __init__(self):
        self.origin = None
        self.samples = []
        self.lock = threading.Lock()
        self.version = 0
        self.fig = Figure(figsize=(9, 3.8), dpi=100, facecolor='white')
        self.canvas = FigureCanvasAgg(self.fig)
        self.left = self.fig.add_subplot(111)
        self.right = self.left.twinx()
        self.count_line, = self.left.plot([], [], color='red', linestyle='-', linewidth=1.5,
                                         label='Axial count (left)')
        self.ratio_line, = self.right.plot([], [], color='red', linestyle='--', linewidth=1.5,
                                          label='Axial ratio (right)')
        self.left.set_xlabel('Elapsed time [s]')
        self.left.set_ylabel('Axial geometric residual count')
        self.right.set_ylabel('Axial / all geometric residuals [%]')
        self.right.set_ylim(0, 100)
        self.left.grid(True, alpha=.25)
        self.left.legend(handles=[self.count_line, self.ratio_line], loc='upper left', fontsize=9)
        self.title = self.left.set_title('Axial residuals')
        self.fig.subplots_adjust(left=.10, right=.89, bottom=.16, top=.86)

    def add(self, stamp, count, total, valid):
        with self.lock:
            if self.origin is None or stamp < self.origin:
                self.origin = stamp
                self.samples.clear()
            elapsed = stamp - self.origin
            if self.samples and elapsed < self.samples[-1][0]:
                self.origin = stamp
                self.samples.clear()
                elapsed = 0.0
            available = valid and total > 0 and 0 <= count <= total
            self.samples.append((elapsed, count if available else np.nan,
                                 100.0 * count / total if available else np.nan))
            # Retain the full time span with bounded display-only memory.
            if len(self.samples) > 10000:
                self.samples = self.samples[::2] + self.samples[-1:]
            self.version += 1

    def render(self):
        with self.lock:
            if not self.samples:
                return None
            values = np.asarray(self.samples)
            version = self.version
        self.count_line.set_data(values[:, 0], values[:, 1])
        self.ratio_line.set_data(values[:, 0], values[:, 2])
        self.left.set_xlim(0, max(1, values[-1, 0]))
        finite = values[:, 1][np.isfinite(values[:, 1])]
        self.left.set_ylim(0, max(10, float(finite.max()) * 1.15) if len(finite) else 10)
        last = values[-1]
        detail = ('count={}   ratio={:.1f}%'.format(int(last[1]), last[2])
                  if np.isfinite(last[1]) else 'classification unavailable')
        self.title.set_text('Axial geometric residuals | ' + detail)
        self.canvas.draw()
        rgb = np.asarray(self.canvas.buffer_rgba())[:, :, :3].copy()
        return version, rgb


def main():
    import rospy
    from geometry_msgs.msg import Vector3Stamped
    from sensor_msgs.msg import Image
    rospy.init_node('axial_residual_plot')
    plot = ResidualPlot()
    pub = rospy.Publisher('/bievr_lio/tunnel/axial_residual_plot', Image, queue_size=1, latch=True)

    def receive(msg):
        plot.add(msg.header.stamp.to_sec(), msg.vector.x, msg.vector.y, msg.vector.z > .5)

    rospy.Subscriber('/bievr_lio/tunnel/axial_residual_stats', Vector3Stamped, receive, queue_size=100)
    last_version = -1
    while not rospy.is_shutdown():
        if pub.get_num_connections() and plot.version != last_version:
            result = plot.render()
            if result:
                last_version, rgb = result
                msg = Image()
                msg.header.stamp = rospy.Time.now()
                msg.height, msg.width = rgb.shape[:2]
                msg.encoding = 'rgb8'
                msg.step = msg.width * 3
                msg.data = rgb.tobytes()
                pub.publish(msg)
        time.sleep(.2)  # wall time: at most 5 Hz, independent of bag timestamps


if __name__ == '__main__':
    main()
