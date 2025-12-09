#!/usr/bin/env python3
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped

from cv_bridge import CvBridge
import cv2
import numpy as np


class RedBallDetector(Node):
    def __init__(self):
        super().__init__('red_ball_detector')

        self.bridge = CvBridge()

        # Topics (from your ros2 topic list)
        # NOTE: Using the raw depth topic requires careful alignment with the color image
        # self.color_topic = '/camera/color/image_raw'
        self.color_topic = '/camera/image'
        self.depth_topic = '/camera/depth_image'
        self.depth_info_topic = '/camera/camera_info'

        self.get_logger().info(f'Subscribing to {self.color_topic} for red ball detection')
        
        # --- NEW CONSTANT: Ball size for reference/future filtering ---
        # 10 inches = 0.254 meters
        self.BALL_DIAMETER_M = 0.254 
        # The code below will detect the center, not verify the size directly.

        # Subscribers
        self.color_sub = self.create_subscription(
            Image,
            self.color_topic,
            self.color_callback,
            10
        )

        self.depth_sub = self.create_subscription(
            Image,
            self.depth_topic,
            self.depth_callback,
            10
        )

        self.depth_info_sub = self.create_subscription(
            CameraInfo,
            self.depth_info_topic,
            self.depth_info_callback,
            1
        )

        # Publisher for 3D ball position
        self.point_pub = self.create_publisher(
            PointStamped,
            'red_ball_point', # Changed topic name for clarity
            10
        )

        # Cache latest depth image + camera intrinsics
        self.latest_depth = None        # (cv2 image)
        self.latest_depth_header = None # (std_msgs/Header)
        self.fx = self.fy = None
        self.cx = self.cy = None

    # ---------- Callbacks ----------

    def depth_callback(self, msg: Image):
        """Store latest depth image (aligned to color)."""
        try:
            # RealSense depth typically in 16UC1 (millimeters)
            depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'depth cv_bridge error: {e}')
            return

        self.latest_depth = depth_image
        self.latest_depth_header = msg.header

    def depth_info_callback(self, msg: CameraInfo):
        """Store intrinsics from CameraInfo."""
        # 1. Store Intrinsics

        # Camera matrix K: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        self.fx = msg.k[0]
        self.fy = msg.k[4]
        self.cx = msg.k[2]
        self.cy = msg.k[5]
        self.get_logger().info(f'Camera Intrinsics initialized and stored. fx={self.fx:.1f}')
        
        # 2. Crucial Step: Destroy the subscription handle
        # This prevents the callback from ever being called again.
        self.destroy_subscription(self.depth_info_sub)
        self.get_logger().info('Depth Info subscription destroyed.')

    def color_callback(self, msg: Image):
        """Detect ball in color image, then use depth+intrinsics to get 3D point."""
        # Convert color image
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'color cv_bridge error: {e}')
            return
        
        # self.get_logger().debug('Trying to detect ball')


        # Detect ball (in 2D pixels)
        success, cx_pix, cy_pix, area = self.detect_ball(cv_image)
        if not success:
            return

        # self.get_logger().debug('Detected ball')

        # Need depth + intrinsics to compute 3D
        if self.latest_depth is None:
            return
        if self.fx is None or self.fy is None:
            return
        
        # self.get_logger().debug('Got depth image and camerea instrinics')


        h, w = self.latest_depth.shape
        if not (0 <= cx_pix < w and 0 <= cy_pix < h):
            return

        # Safety check: Get an average depth around the center pixel instead of just one pixel
        # This reduces noise and improves robustness.
        # depth_raw = float(self.latest_depth[cy_pix, cx_pix])
        
        # Taking a 5x5 window around the center pixel for a more stable depth reading
        window_size = 5
        y_start = max(0, cy_pix - window_size // 2)
        y_end = min(h, cy_pix + window_size // 2 + 1)
        x_start = max(0, cx_pix - window_size // 2)
        x_end = min(w, cx_pix + window_size // 2 + 1)
        
        depth_window = self.latest_depth[y_start:y_end, x_start:x_end]
        
        # Filter out zero depth readings (invalid/out of range) and calculate the mean
        valid_depths = depth_window[depth_window > 0]
        
        if len(valid_depths) == 0:
            return
            
        depth_raw = np.mean(valid_depths)
        
        # For RealSense Camera:
        # Convert mm -> meters (most RealSense depth images are in mm)
        # depth_m = depth_raw / 1000.0

        # For rgbd gazebo simulation Camera:
        depth_m = depth_raw

        # Deproject pixel (u,v,Z) to 3D (X,Y,Z) in camera frame
        # X = (u - cx) * Z / fx
        # Y = (v - cy) * Z / fy
        X = (cx_pix - self.cx) * depth_m / self.fx
        Y = (cy_pix - self.cy) * depth_m / self.fy
        Z = depth_m # Z is the depth along the camera's Z axis

        # Build PointStamped
        pt = PointStamped()
        
        # Use depth header / frame_id (e.g., camera_depth_optical_frame)
        if self.latest_depth_header is not None:
            pt.header.stamp = self.latest_depth_header.stamp
            pt.header.frame_id = self.latest_depth_header.frame_id
        else:
            pt.header.stamp = msg.header.stamp
            pt.header.frame_id = msg.header.frame_id

        pt.point.x = float(X)
        pt.point.y = float(Y)
        pt.point.z = float(Z)

        self.point_pub.publish(pt)

        self.get_logger().info(
            f'RED BALL 3D: [{X:.2f}, {Y:.2f}, {Z:.2f}] m '
            f'(pixel=({cx_pix}, {cy_pix}), area={area:.1f})'
        )

    # ---------- Helper: HSV detection (KEY CHANGE HERE) ----------

    def detect_ball(self, cv_image):
        """Return (success, cx, cy, area) in pixel coords if ball is found."""
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # --- KEY CHANGE: Red color detection in HSV ---
        # Red is special because it wraps around 0 in HSV (0-180 in OpenCV)
        # We need two ranges: one near 0/180 and one near 0.
        
        # Red Range 1: Near 0 (e.g., 0-10)
        lower_red_1 = np.array([0, 100, 100])
        upper_red_1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)

        # Red Range 2: Near 180 (e.g., 170-180)
        lower_red_2 = np.array([160, 100, 100])
        upper_red_2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        
        # Combine the masks
        mask = cv2.bitwise_or(mask1, mask2)
        # -----------------------------------------------

        # Morphological operations for noise reduction
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) # erosion followed by dilation
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # dilation followed by erosion

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return False, 0, 0, 0.0

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        # Area filter (can be made adaptive using self.BALL_DIAMETER_M and Z depth)
        if area < 500: # Increased threshold slightly since 10 inches is a large ball
            return False, 0, 0, 0.0

        M = cv2.moments(largest)
        if M['m00'] == 0:
            return False, 0, 0, 0.0

        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        return True, cx, cy, area


def main(args=None):
    rclpy.init(args=args)
    node = RedBallDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()