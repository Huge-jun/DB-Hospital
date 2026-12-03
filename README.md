# DB-Hospital

DB-Hospital은 Pinky 모바일 로봇의 자율주행, 장애물 인식, 도킹을 위한 ROS 2 프로젝트입니다. FMS에서 받은 작업을 Nav2로 실행하고, 카메라와 LiDAR 정보를 결합해 주행 중 장애물을 인식합니다. 도킹 모듈은 ArUco 마커에서 추정한 상대 자세와 저장된 기준 자세를 비교해 로봇을 정렬합니다.

## 저장소 구성

| 경로 | 기능 |
| --- | --- |
| [`src/pinky_navigation/`](src/pinky_navigation/) | Nav2 주행 설정, 지도와 진입 금지 구역, FMS 작업 접수·실행·상태 보고 |
| [`src/pinky_semantic_perception/`](src/pinky_semantic_perception/) | YOLO 객체 검출, 카메라·LiDAR 융합, Nav2 장애물 정보 생성 |
| [`src/pinky_docking/`](src/pinky_docking/) | ArUco 자세 추정, 도킹 정렬 및 제어 |
| [`src/pinky_interfaces/`](src/pinky_interfaces/) | 도킹 오차 메시지와 Pinky 서비스 정의 |
| [`fms_msgs/`](fms_msgs/) | FMS 작업 명령, 접수 응답, 실행 결과 및 로봇 상태 메시지 |
| [`aruco_marker/`](aruco_marker/) | 체커보드 카메라 보정과 도킹 기준 자세 저장을 위한 보조 스크립트 |

## 빌드

ROS 2 Jazzy, colcon, Nav2를 준비하고 Pinky 환경에서 필요한 외부 패키지를 설치합니다. 도킹 launch가 사용하는 `pinky_sensor_adc`는 Pinky 환경에서 별도로 준비해야 합니다.

저장소 루트에서 실행합니다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --base-paths src fms_msgs
source install/setup.bash
```

## ROS 2 실행 진입점

| 기능 | 명령 |
| --- | --- |
| FMS 연동과 Nav2 주행 | `ros2 launch pinky_navigation fms_bringup.launch.xml` |
| 카메라·LiDAR 기반 장애물 인식 | `ros2 launch pinky_semantic_perception perception.launch.xml` |
| ArUco 도킹 | `ros2 launch pinky_docking docking_monitor.launch.py` |

실기에서는 카메라·LiDAR·오도메트리 토픽과 TF를 로봇 설정에 맞춥니다. 인식 launch의 `model`과 `yolo_python`에는 실제 모델 파일과 YOLO가 설치된 Python 경로를 지정합니다. 도킹에는 카메라 보정값과 도킹 기준 자세가 필요하며, 사용 중인 설정은 [도킹 설정 폴더](src/pinky_docking/config/)에서 확인할 수 있습니다.

현재 `aruco_marker/`의 보정·기준 자세 저장 스크립트는 삭제된 `pinky_aruco_lcd`와 `aruco_viewer` 모듈을 각각 참조합니다. 보조 스크립트를 실행하려면 이 의존성을 먼저 정리해야 합니다.
