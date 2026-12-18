---
title: XLeRobot Ping-Pong Juggler
emoji: 🏓
colorFrom: yellow
colorTo: red
sdk: static
pinned: false
license: apache-2.0
short_description: Two robot arms juggle ping-pong balls in MuJoCo WASM with RL
tags:
  - robotics
  - mujoco
  - reinforcement-learning
  - webassembly
  - xlerobot
  - so-101
---

# XLeRobot ping-pong juggler

Both arms of an [XLeRobot](https://github.com/Vector-Wangel/XLeRobot) (two SO-101 arms on a mobile base, with a
pan/tilt head camera) bounce a ping-pong ball each. Everything runs in this browser tab: MuJoCo 3.17.0 compiled to
WebAssembly steps the physics, and the controller and the RL policy run in JavaScript at 30 Hz. There is no server.

## What to try

1. **Turn the RL policy off and on.** Under *Controller*, pick *Mirror law* or *Mirror law + RL policy*. You can switch
   while the balls are in the air.
2. **Look through the late camera.** Under *Ball position from*, pick *Head and wrist cameras*. The controller then
   sees the ball only through the camera model the policy trained with: 18-30 fps, 70-160 ms late, noisy, with dropped
   frames. A Kalman filter that replays each late frame at its capture time turns the frames into an estimate, drawn
   as the orange ball. From the exact simulator state, the mirror law alone keeps both balls up. Through the late
   camera it loses them, and the RL policy was trained to correct for that.
3. **Make it harder.** Untick *Random each drop* and set the camera latency to 160 ms.
4. **Drop a ball yourself.** Click near a paddle to drop that ball there, and watch the head and wrist camera insets.

## How it works

- **Mirror law:** a hand-written controller that moves only the two wrist joints. The blade height mirrors the ball's
  height, and tilting the blade at impact sends the ball back over the centre.
- **RL policy:** a small MLP (2 x 128, tanh) trained with PPO on the CPU. It adds a correction to the mirror law's
  command: up to 2 cm of blade height and 0.1 rad of tilt. It takes 30 inputs: the tracker's estimate, its
  uncertainty and age, the predicted landing point, the blade pose from forward kinematics, the mirror law's command
  and the last two actions. These are the values the robot will have.
- **Training:** a 400-iteration curriculum ramps the conditions from easy to fully random (latency, frame rate,
  restitution, servo gains, command delay). On 400 held-out 20 s arm-episodes, 72 % reach 50 bounces, against 18 %
  for the mirror law alone. That is not yet the target of 50 bounces every time.
- **Same physics as training:** this page runs the training environment's own MuJoCo model, at the same MuJoCo
  version. The controller is a JavaScript port of the Python, tested against recorded Python runs.

This is the simulation half of the project. The hardware runs come next, with the same policy file and the robot's
own runtime.

## Source

- [thingtank-in/xlerobot_web_sim](https://github.com/thingtank-in/xlerobot_web_sim): this page and its exporter.
- [thingtank-in/xlerobot_playground](https://github.com/thingtank-in/xlerobot_playground/tree/main/experiments/pingpong):
  the juggle environment, training and evaluation.
- [thingtank-in/xlerobot_rl](https://github.com/thingtank-in/xlerobot_rl): the XLeRobot MuJoCo scene, the ball tracker
  and the CPU PPO trainer.

Apache-2.0. Robot models: SO-101 (TheRobotStudio, Apache-2.0), MakerMods XLeRobot base (Apache-2.0), paddle (MIT).
The browser-sandbox approach follows [Welt-liu's reBot ping-pong sandbox](https://github.com/Welt-liu/rebot-b601-pingpong).
