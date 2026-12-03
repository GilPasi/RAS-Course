# Homework 2 – student_solution

## 1. Unit Tests (Function Verification)

Run the unit tests from the repository root (`~/RAS-Course-02`) to verify coordinate transformations, C-space inflation, edge collision checking, and A* graph search:

```bash
cd ~/RAS-Course-02 && \
source /opt/ros/jazzy/setup.bash && \
source assignments/hw02/my_solution/install/setup.bash && \
pytest -v assignments/hw02/my_solution/student_solution/test/test_planner.py
```


## 2. Build, and Run

From the repository root directory (`~/RAS-Course-02`), run the student_solution:

```bash
cd ~/RAS-Course-02 && \
source /opt/ros/jazzy/setup.bash && \
colcon --log-base assignments/hw02/my_solution/log build \
  --symlink-install --base-paths assignments/hw02/my_solution \
  --build-base assignments/hw02/my_solution/build \
  --install-base assignments/hw02/my_solution/install && \
source assignments/hw02/sim_ws/install/setup.bash && \
source assignments/hw02/my_solution/install/setup.bash && \
ros2 run student_solution planner_node --ros-args -p seed:=1
```