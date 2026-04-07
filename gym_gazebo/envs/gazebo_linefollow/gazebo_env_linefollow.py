
import cv2
import gym
import math
import rospy
import roslaunch
import time
import numpy as np
from numpy.typing import NDArray

from cv_bridge import CvBridge, CvBridgeError
from gym import utils, spaces
from gym_gazebo.envs import gazebo_env
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from sensor_msgs.msg import Image
from time import sleep

from gym.utils import seeding
from enum import Enum

import random

class Action(Enum):
    FAST_FORWARD  = 1
    SLOW_FORWARD  = 2
    FORWARD_LEFT  = 3
    FORWARD_RIGHT = 4
    STOP_LEFT     = 5
    STOP_RIGHT    = 6

    @classmethod
    def random(cls):
        return random.choice(list(cls))


class Gazebo_Linefollow_Env(gazebo_env.GazeboEnv):

    def __init__(self):
        # Launch the simulation with the given launchfile name
        LAUNCH_FILE = '/home/fizzer/enph353_gym-gazebo-noetic/gym_gazebo/envs/ros_ws/src/linefollow_ros/launch/linefollow_world.launch'
        gazebo_env.GazeboEnv.__init__(self, LAUNCH_FILE)
        self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy('/gazebo/reset_world', Empty)

        self.actions = [
            Action.FAST_FORWARD,
            Action.SLOW_FORWARD,
            Action.FORWARD_LEFT,
            Action.FORWARD_RIGHT,
            Action.STOP_LEFT,
            Action.STOP_RIGHT,
        ]

        self.reward_range = (-np.inf, np.inf)
        self.episode_history = []

        self._seed()

        self.bridge = CvBridge()
        self.timeout = 0  # Used to keep track of images with no line detected


    def process_image(self, data):
        '''
            @brief Coverts data into a opencv image and displays it
            @param data : Image data from ROS

            @retval (state, done)
        '''
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

        # cv2.imshow("raw", cv_image)

        # Done: Analyze the cv_image and compute the state array and
        # episode termination condition.
        #D: A
        # The state array is a list of 3 elements indicating where in the
        # image the line is:
        # i.e.
        #    [1, 0, 0] indicates line is on the left
        #    [0, 1, 0] indicates line is in the center
        #
        # The episode termination condition should be triggered when the line
        # is not detected for more than 1 frame. In this case set the done
        # variable to True.
        #
        # You can use the self.timeout variable to keep track of which frames
        # have no line detected.

        NUM_BINS = 3
        state = [0, 0, 0]

        try:
            x, y = self.find_line(cv_image)
        except ValueError:
            return [0, 0, 0], True # No line found!

        w = cv_image.shape[1]

        width_frac = x / (w + 1)  # Add 1 to w so we do not get exactly 1.00
        bin_idx = math.floor(NUM_BINS * width_frac)
        state[bin_idx] = 1

        return state, False

    def _seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def step(self, action):
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print("/gazebo/unpause_physics service call failed")

        self.episode_history.append(action)

        vel_cmd = Twist()

        if action == Action.FAST_FORWARD:
            vel_cmd.linear.x = 0.5
            vel_cmd.angular.z = 0.0
        elif action == Action.SLOW_FORWARD:
            vel_cmd.linear.x = 0.3
            vel_cmd.angular.z = 0.0
        elif action == Action.FORWARD_LEFT:
            vel_cmd.linear.x = 0.3
            vel_cmd.angular.z = 0.5
        elif action == Action.FORWARD_RIGHT:
            vel_cmd.linear.x = 0.3
            vel_cmd.angular.z = -0.5
        elif action == Action.STOP_LEFT:
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = 0.5
        elif action == Action.STOP_RIGHT:
            vel_cmd.linear.x = 0.0
            vel_cmd.angular.z = -0.5
        else:
            raise ValueError("Unexpected action!")

        self.vel_pub.publish(vel_cmd)

        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw', Image,
                                              timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        state, done = self.process_image(data)

        # Set the rewards for your action
        if not done:
            if action == Action.FAST_FORWARD:
                reward = 4
            elif action == Action.SLOW_FORWARD:
                reward = 3
            elif action in (Action.FORWARD_LEFT, Action.FORWARD_RIGHT):
                reward = 3
            elif action in (Action.STOP_LEFT, Action.STOP_RIGHT):
                reward = -0.01
            else:
                raise ValueError("Unexpected action!")
        else:
            reward = -200

        return state, reward, done, {}

    def reset(self):

        print("Episode history: {}".format(self.episode_history))
        self.episode_history = []
        print("Resetting simulation...")
        # Resets the state of the environment and returns an initial
        # observation.
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            # reset_proxy.call()
            self.reset_proxy()
        except (rospy.ServiceException) as e:
            print ("/gazebo/reset_simulation service call failed")

        # Unpause simulation to make observation
        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            # resp_pause = pause.call()
            self.unpause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/unpause_physics service call failed")

        # read image data
        data = None
        while data is None:
            try:
                data = rospy.wait_for_message('/pi_camera/image_raw',
                                              Image, timeout=5)
            except:
                pass

        rospy.wait_for_service('/gazebo/pause_physics')
        try:
            # resp_pause = pause.call()
            self.pause()
        except (rospy.ServiceException) as e:
            print ("/gazebo/pause_physics service call failed")

        self.timeout = 0
        state, done = self.process_image(data)

        return state

    @staticmethod
    def get_x_indices_on_line(image: NDArray, row_idx: int) -> NDArray:
        """
        Produces an array which has the x-index for pixels on the line,
        and zero otherwise
        """
        red_channel_threshold: int = 80

        sample_row = image[row_idx]  # Dimension is (cols, rows)
        red_channel = sample_row[:, 2]  # Note: OpenCV uses BGR

        x_indices = np.indices(red_channel.shape)[0]
        indices_on_line = x_indices[red_channel < red_channel_threshold]

        return indices_on_line

    @staticmethod
    def find_line(image: NDArray) -> tuple:
        """Locate the line in a frame from raw_video_feed.mp4

        Aims to find a point on the line at a consistent height in the image,
        near the bottom of the frame.

        Args:
            image: Frame in which to find a point on the line

        Returns:
            (x, y) coordinates of a point on the line

        Raises:
            ValueError: If the line is not found in the bottom 30 image rows
        """
        image_height: int = image.shape[0]
        sample_row_idx: int = image_height - 30

        indices_on_line = Gazebo_Linefollow_Env.get_x_indices_on_line(image, sample_row_idx)

        # If the line is not found, move down in the image
        while len(indices_on_line) == 0:
            sample_row_idx += 1
            indices_on_line = Gazebo_Linefollow_Env.get_x_indices_on_line(image, sample_row_idx)
            if sample_row_idx == (image_height - 1):
                raise ValueError("Line not found in image!")

        x: int = int(indices_on_line.mean())
        y: int = sample_row_idx

        return x, y