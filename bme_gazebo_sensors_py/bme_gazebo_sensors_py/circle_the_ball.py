import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, Twist
import tf2_ros
from tf2_geometry_msgs.tf2_geometry_msgs import do_transform_pose
import numpy as np
import transforms3d.euler as euler


class CircleTheBall(Node):
    """
    Subscribes: /red_ball_point (geometry_msgs/PointStamped) in odom frame
    Publishes:  /cmd_vel   (geometry_msgs/Twist)

    Goal:
      - Keep the red ball centered horizontally in the image (x ≈ 0)
      - Keep the ball at a roughly constant depth (z ≈ target_distance)
      - Publish at a fixed rate so /cmd_vel is always visible
    """

    def __init__(self):
        super().__init__('circle_the_ball')

        # Parameters
        self.declare_parameter('target_distance', 1.0)   # meters
        self.declare_parameter('k_dist', 0.8)            # gain for distance
        self.declare_parameter('k_yaw', 1.2)             # gain for centering
        self.declare_parameter('max_linear', 0.4)
        self.declare_parameter('max_angular', 1.0)

        self.target_distance = self.get_parameter('target_distance').value
        self.k_dist = self.get_parameter('k_dist').value
        self.k_yaw = self.get_parameter('k_yaw').value
        self.max_linear = self.get_parameter('max_linear').value
        self.max_angular = self.get_parameter('max_angular').value

        # Last ball pose
        self.last_ball = None
        self.last_ball_time = None
        self.ball_timeout = 1.0  # seconds

        # Publisher: /cmd_vel
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # Subscriber: /ball_pose from your camera_listener
        self.ball_sub = self.create_subscription(
            PointStamped,
            '/red_ball_point',
            self.red_ball_callback,
            10
        )

        # TF Setup

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Control loop timer (20 Hz)
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info('circle_the_ball started: listening to /red_ball_point and publishing /cmd_vel')

    def red_ball_callback(self, msg: PointStamped):
        self.last_ball = msg
        self.last_ball_time = self.get_clock().now()

    def control_loop(self):
        twist = Twist()

        # If we haven’t seen the ball recently, stop the robot
        now = self.get_clock().now()
        if self.last_ball is None or self.last_ball_time is None:
            self.cmd_pub.publish(twist)
            return

        dt = (now - self.last_ball_time).nanoseconds * 1e-9
        if dt > self.ball_timeout:
            # Ball lost: stop
            self.cmd_pub.publish(twist)
            return
        

        # --- START TRY/EXCEPT BLOCK FOR TF LOOKUP ---
        try:
            # Transform point coords from Odom frame to Base Link:
            #  x: forward, y: left, z: up
            # We'll use:
            #   x - forward for depth
            #   y - for left right centering

            trans = self.tf_buffer.lookup_transform('base_link', 'odom', rclpy.time.Time()).transform
            x = trans.translation.x
            y = trans.translation.y
        except tf2_ros.TransformException as ex:
            # If the transform is not available (e.g., startup delay), log a warning and stop.
            self.get_logger().warn(f"Waiting for transform 'odom' -> 'base_link': {ex}")
            self.cmd_pub.publish(twist) # Send zero velocity (stop)
            return # Exit the control loop this iteration
        # --- END TRY/EXCEPT BLOCK ---


        # Distance control: keep ball at target_distance
        dist_error = x - self.target_distance      # positive if ball is farther away
        v_forward = self.k_dist * dist_error * -1  # move forward if ball is far

        # Centering control: yaw to drive x -> 0
        yaw_error = y                              # positive if ball is to the right
        w_yaw = self.k_yaw * yaw_error * -1        # turn toward ball

        # Clamp speeds
        if v_forward > self.max_linear:
            v_forward = self.max_linear
        if v_forward < -self.max_linear:
            v_forward = -self.max_linear

        if w_yaw > self.max_angular:
            w_yaw = self.max_angular
        if w_yaw < -self.max_angular:
            w_yaw = -self.max_angular

        twist.linear.x = float(v_forward)
        twist.angular.z = float(w_yaw)
        # twist.linear.y = float(0.1)

        self.get_logger().info(twist)


        self.cmd_pub.publish(twist)


def main(args=None):
    rclpy.init(args=args)
    node = CircleTheBall()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()