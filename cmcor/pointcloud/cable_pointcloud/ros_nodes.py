"""ROS inference, PointCloud2 relay and Mini PC display entry points."""
import sys
import json
import queue
import threading
import time
import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
from sensor_msgs.msg import PointCloud2, PointField, Image


def stamp_message(message, stamp_ns, frame_id):
    message.header.frame_id = frame_id
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(int(stamp_ns), 10**9)
    return message


def point_message(stamp_ns, frame_id, point):
    message = stamp_message(PointStamped(), stamp_ns, frame_id)
    message.point.x, message.point.y, message.point.z = map(float, point)
    return message


def binary_mask_message(stamp_ns, frame_id, mask):
    message = stamp_message(Image(), stamp_ns, frame_id)
    message.height, message.width = mask.shape
    message.encoding = 'mono8'
    message.step = message.width
    message.data = ((mask > 0).astype(np.uint8) * 255).tobytes()
    return message


def cloud_message(metadata, points, colors):
    message = PointCloud2()
    message.header.frame_id = metadata['frame_id']
    message.header.stamp.sec, message.header.stamp.nanosec = divmod(metadata['timestamp_ns'], 10**9)
    message.height, message.width = 1, len(points)
    message.fields = [PointField(name=n, offset=i*4, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate(('x', 'y', 'z'))]
    message.is_bigendian = False
    message.point_step = 16
    message.row_step = message.width * message.point_step
    packed = np.zeros((len(points), 4), dtype='<f4')
    packed[:, :3] = points
    if colors is not None:
        rgb = np.asarray(colors, dtype=np.uint32)
        packed.view('<u4')[:, 3] = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    message.fields.append(PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1))
    message.data = packed.tobytes()
    message.is_dense = bool(np.isfinite(points).all())
    return message


def decode_cloud(message):
    if message.point_step != 16 or message.height != 1 or message.is_bigendian:
        raise ValueError('Expected little-endian XYZ/RGB cloud from cable_pointcloud')
    if len(message.data) != message.width * 16:
        raise ValueError('Invalid PointCloud2 data length')
    fields = {f.name: (f.offset, f.datatype, f.count) for f in message.fields}
    if any(fields.get(n) != (i*4, PointField.FLOAT32, 1) for i, n in enumerate(('x', 'y', 'z'))):
        raise ValueError('Invalid XYZ fields')
    if fields.get('rgb') != (12, PointField.UINT32, 1):
        raise ValueError('Invalid RGB field')
    packed = np.frombuffer(bytes(message.data), dtype='<f4').reshape(-1, 4)
    rgb = packed.view('<u4')[:, 3]
    colors = np.column_stack(((rgb >> 16) & 255, (rgb >> 8) & 255, rgb & 255)).astype(np.uint8)
    valid = np.isfinite(packed[:, :3]).all(axis=1)
    return packed[valid, :3].copy(), colors[valid]


def inference_main():
    # Keep existing CLI flags and recording behavior; remove ROS-specific arguments.
    argv = rclpy.utilities.remove_ros_args(sys.argv)
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('sam3_pointcloud')
    pub = node.create_publisher(PointCloud2, '/cable_pointcloud/internal', qos_profile_sensor_data)
    first_grasp_pub = node.create_publisher(
        PointStamped, '/cable_interaction/first_grasp_point',
        QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    inward_pub = node.create_publisher(
        PointCloud2, '/cable_interaction/first_grasp_inward_path',
        QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    candidate_pub = node.create_publisher(
        String, '/cable_interaction/first_grasp_candidates',
        QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    from .first_grasp import find_first_grasps

    next_grasp_update = 0.

    def publish_first_grasp(metadata, mask, depth):
        nonlocal next_grasp_update
        now = time.monotonic()
        if now < next_grasp_update or not first_grasp_pub.get_subscription_count():
            return
        next_grasp_update = now + .5
        try:
            candidates, _, _ = find_first_grasps(
                mask, depth, np.asarray(metadata['camera_info']['camera_matrix']))
            if candidates:
                payload = {'timestamp_ns': int(metadata['timestamp_ns']), 'frame_id': metadata['frame_id'],
                           'candidates': [{'point': c['camera_point_m'], 'inward': c['inward_points_camera_m'],
                                           'outward': c['outward_points_camera_m']} for c in candidates]}
                candidate_pub.publish(String(data=json.dumps(payload, allow_nan=False)))
                points = np.asarray(candidates[0]['inward_points_camera_m'], dtype=np.float32).reshape(-1, 3)
                inward_pub.publish(cloud_message(metadata, points, None))
                first_grasp_pub.publish(point_message(
                    metadata['timestamp_ns'], metadata['frame_id'], candidates[0]['camera_point_m']))
        except (ValueError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
            node.get_logger().warning(f'First grasp candidate skipped: {exc}')

    mask_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
    mask_pub = node.create_publisher(Image, '/cable_interaction/sam3_target_mask', mask_qos)
    mask_requests = queue.Queue(maxsize=1)
    def request_mask(message):
        from .rgbd_transport import decode_image
        try:
            rgb = decode_image(message, 'bgr8')
            request = (message.header, rgb)
            try:
                mask_requests.put_nowait(request)
            except queue.Full:
                try:
                    mask_requests.get_nowait()
                except queue.Empty:
                    pass
                mask_requests.put_nowait(request)
        except (ValueError, TypeError, queue.Full) as exc:
            node.get_logger().warning(f'Invalid SAM3 target request: {exc}')
    request_subscription = node.create_subscription(Image, '/cable_interaction/sam3_target_request', request_mask, mask_qos)
    def publish_requested_mask(header, mask):
        message = Image()
        message.header = header
        message.height, message.width = mask.shape
        message.encoding = 'mono8'
        message.step = message.width
        message.data = np.ascontiguousarray(mask, dtype=np.uint8).tobytes()
        mask_pub.publish(message)
    stop_event = threading.Event()
    thread = None
    original = sys.argv
    try:
        from .inference import main
        from .inference_args import parse_args
        from .ros_rgbd_input import RosRgbdInput
        from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
        sys.argv = argv
        args = parse_args()
        source = RosRgbdInput(node, args.topic_prefix)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        def receive():
            try:
                while rclpy.ok() and not stop_event.is_set():
                    executor.spin_once(timeout_sec=.1)
            except ExternalShutdownException:
                pass
            except Exception as exc:
                node.get_logger().error(f'RGB-D subscription thread failed: {exc}')
            finally:
                stop_event.set()
        thread = threading.Thread(target=receive, name='rgbd-subscriptions', daemon=True)
        thread.start()
        node.get_logger().info('Direct RGB-D subscriptions active; SAM3 consumes latest paired frame in memory')
        main(source, on_cloud=lambda metadata, points, colors: pub.publish(cloud_message(metadata, points, colors)),
             stop_event=stop_event, mask_requests=mask_requests, on_requested_mask=publish_requested_mask,
             on_mask=publish_first_grasp)
    finally:
        sys.argv = original
        stop_event.set()
        if thread is not None:
            thread.join(2)
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
        node.destroy_node()


def publisher_main():
    rclpy.init()
    node = rclpy.create_node('pointcloud_publisher')
    node.declare_parameter('input_topic', '/cable_pointcloud/internal')
    node.declare_parameter('output_topic', '/cable_camera/cable_points')
    node.declare_parameter('output_reliability', 'reliable')
    reliability = node.get_parameter('output_reliability').value
    if reliability not in ('reliable', 'best_effort'):
        node.destroy_node()
        rclpy.shutdown()
        raise ValueError('output_reliability must be reliable or best_effort')
    output_qos = QoSProfile(depth=5, reliability=(ReliabilityPolicy.RELIABLE
        if reliability == 'reliable' else ReliabilityPolicy.BEST_EFFORT))
    pub = node.create_publisher(PointCloud2, node.get_parameter('output_topic').value, output_qos)
    node.create_subscription(PointCloud2, node.get_parameter('input_topic').value, pub.publish, qos_profile_sensor_data)
    node.get_logger().info(f'Publishing cable PointCloud2 to Mini PC: reliability={reliability}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def viewer_main():
    from .runtime import MatplotlibViewer
    rclpy.init()
    node = rclpy.create_node('pointcloud_viewer')
    node.declare_parameter('topic', '/cable_camera/cable_points')
    node.declare_parameter('view_rgb', False)
    viewer = MatplotlibViewer(True, use_rgb=node.get_parameter('view_rgb').value)
    latest = []
    def receive(message):
        try:
            latest[:] = [decode_cloud(message)]
        except ValueError as exc:
            node.get_logger().warning(str(exc))
    node.create_subscription(PointCloud2, node.get_parameter('topic').value, receive, qos_profile_sensor_data)
    try:
        while rclpy.ok() and not viewer.closed:
            rclpy.spin_once(node, timeout_sec=.01)
            if latest and not viewer.update(*latest.pop()):
                break
            viewer.plt.pause(.01)
    except KeyboardInterrupt:
        pass
    finally:
        viewer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
