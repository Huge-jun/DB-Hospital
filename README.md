# DB-Hospital

**ROS 2 기반 병원 다중 로봇 관제 연동 및 자율주행 시스템**

Pinky 모바일 로봇이 병원 관제 시스템(FMS)의 명령을 받아 목적지로 이동하고 충전 구역에 도킹하는 팀 프로젝트입니다. 저는 시스템 아키텍처를 설계하고, 지도 작성부터 주행 중 장애물 대응과 최종 도킹까지 로봇의 이동을 담당했습니다.

## 시연 영상

| Keepout Filter 기반 진입 제한 | 자동 도킹 |
| --- | --- |
| ![Keepout Filter 시연](docs/demo/keepout.gif) | ![자동 도킹 시연](docs/demo/docking.gif) |
| 진입 제한 영역을 고려한 자율주행 | 목표 지점 접근 및 충전 구역 도킹 |

두 시연 GIF는 README에서 자동으로 반복 재생됩니다.

## 내가 맡은 부분 · 박태준

| 담당 영역 | 설계와 구현 | 관련 코드 |
|---|---|---|
| 시스템 아키텍처 설계 | 관제 명령, 인식 결과, 주행과 도킹을 연결하는 ROS 2 시스템 설계 | [시스템 구성도](#소프트웨어-아키텍처) |
| SLAM 및 Nav2 | 지도 작성, 위치 추정, 경로 계획과 추종을 구성하고 주행 파라미터 튜닝 | [SLAM 설정](src/pinky_navigation/params/mapper_params.yaml) · [Nav2 설정](src/pinky_navigation/params/nav2_params.yaml) |
| 장애물 회피·대기 | 검출된 장애물 정보를 주행 비용 지도에 반영하고 경로상 사람 감지 시 대기한 뒤 남은 경로로 복귀 | [주행 상태 제어](src/pinky_navigation/semantic_nav/semantic_nav_proxy.py) |
| Keepout Filter | 물리적 장벽이 없는 출입 제한 구역을 마스크로 정의하고 전역·지역 비용 지도에 적용 | [제한 구역 마스크](src/pinky_navigation/map/1f_filter_mask.yaml) |
| ArUco 기반 도킹 | Nav2로 도킹 위치에 접근하고 마커 인식 후 초음파 거리로 후진과 정지 제어 | [마커 검출](src/pinky_docking/pinky_docking/aruco_detector.py) · [도킹 제어](src/pinky_docking/pinky_docking/ultrasonic_docking.py) |

**팀원과의 역할 분담** — 장애물 검출은 팀원이 담당했습니다. 저는 검출 결과를 받아 로봇이 경로를 바꿔 회피할지, 멈춰 기다릴지 결정하고 주행을 재개하는 부분을 구현했습니다.

## 목차

- [주요 기능](#주요-기능)
- [소프트웨어 아키텍처](#소프트웨어-아키텍처)
- [FMS 통신](#fms-통신)
- [SLAM 및 Nav2 자율주행](#slam-및-nav2-자율주행)
- [Keepout Filter](#keepout-filter)
- [카메라·LiDAR 기반 장애물 인식](#카메라lidar-기반-장애물-인식)
- [자동 도킹](#자동-도킹)
- [기술 스택](#기술-스택)
- [프로젝트 구조](#프로젝트-구조)
- [빌드 및 실행 방법](#빌드-및-실행-방법)

## 주요 기능

| 기능 | 설명 |
| --- | --- |
| FMS 작업 연동 | ROS 2 메시지를 통한 작업 접수, 검증, 실행, 취소 및 상태 보고 |
| 지도 생성 및 위치 추정 | SLAM Toolbox 기반 지도 작성, AMCL 기반 위치 추정 |
| 자율주행 | Nav2 기반 경로 계획, 추종 및 목표 도달 |
| 진입 제한 | Keepout Filter를 이용한 Global/Local Costmap 기반 진입 금지 영역 설정 |
| 장애물 인식 | YOLO 기반 사람·의자 검출과 LiDAR 거리 정보 융합 |
| 안전 주행 | 주행 경로에서 사람을 감지하면 정지하고 안전 조건 충족 후 주행 재개 |
| 자동 도킹 | Nav2 목표 접근, ArUco 마커 확인 및 초음파 거리 기반 후진 도킹 |

> 이 저장소는 FMS 전체 서버 및 관제 UI가 아닌 로봇 측 작업 실행, 주행, 인지와 도킹 모듈을 중심으로 구성되어 있습니다.

## 소프트웨어 아키텍처

![DB-Hospital 시스템 아키텍처](docs/system_architecture.webp)

## FMS 통신

FMS에서 작업을 접수하는 단계와 실제 주행을 실행하는 단계를 분리했습니다. 로봇 ID, 작업 ID, 지도 정보와 요청 데이터를 검증하고, 실행 요청에 따라 단일 목표 또는 복수 Waypoint를 Nav2 Action으로 전달합니다. 작업 취소 및 결과 보고도 별도의 인터페이스로 관리합니다.

| Topic | 메시지 타입 | 역할 |
| --- | --- | --- |
| `/fms/task/command` | `TaskCommand` | 작업 전달 |
| `/fms/task/ack` | `TaskAck` | 접수 및 검증 결과 |
| `/fms/task/execute` | `TaskExecute` | 작업 실행 요청 |
| `/fms/task/result` | `TaskResult` | 실행 결과 보고 |
| `/fms/task/cancel` | `TaskCancel` | 취소 요청 |
| `/fms/task/cancel_ack` | `TaskCancelAck` | 취소 응답 |
| `/fms/robot/status` | `RobotStatus` | 로봇 상태 보고 |

관련 구현: [FMS Nav2 Executor](src/pinky_navigation/fms_nav/), [ROS 2 메시지 정의](fms_msgs/msg/)

## SLAM 및 Nav2 자율주행

SLAM Toolbox를 이용해 주행 공간의 Occupancy Grid Map을 생성하고, 저장된 지도와 AMCL을 활용하여 로봇의 위치를 추정합니다. Nav2의 Planner와 Controller를 이용해 목표 위치까지 경로를 계획하고 추종합니다.

| 구성 요소 | 적용 기술 |
| --- | --- |
| Mapping | SLAM Toolbox |
| Localization | AMCL |
| Global Planner | Navfn Planner |
| Controller | Regulated Pure Pursuit |
| Costmap | Static, Obstacle, Voxel, Inflation Layer |
| Goal Checker | 위치·방향 오차 기반 목표 도달 확인 |

로봇의 크기와 주행 환경에 맞춰 속도, Lookahead Distance, Inflation Radius, 목표 도달 허용 오차를 조정했습니다. 설정값은 [Nav2 파라미터](src/pinky_navigation/params/nav2_params.yaml)에서 확인할 수 있습니다.

## Keepout Filter

병원 내 로봇이 통과하면 안 되는 영역을 물리적 장애물 없이도 지도에서 지정할 수 있도록 Keepout Filter를 적용했습니다. 원본 지도와 별도의 Mask를 사용하고, Global Costmap과 Local Costmap에서 진입 제한 정보를 반영합니다.

```mermaid
flowchart LR
    Mask[Keepout Mask] --> S[Mask Server]
    Info[Filter Info Server] --> K[Keepout Filter]
    S --> K
    K --> G[Global Costmap]
    K --> L[Local Costmap]
    G --> P[경로 계획]
    L --> C[경로 추종]
```

- 지도: [`1f_map_f.yaml`](src/pinky_navigation/map/1f_map_f.yaml)
- 진입 제한 Mask: [`1f_filter_mask.yaml`](src/pinky_navigation/map/1f_filter_mask.yaml)
- 설정: [`nav2_params.yaml`](src/pinky_navigation/params/nav2_params.yaml)

## 카메라·LiDAR 기반 장애물 인식

다음은 팀의 장애물 검출 결과가 제가 맡은 주행 제어로 이어지는 과정입니다.

LiDAR만으로는 장애물의 종류를 구분하기 어려우므로 RGB 카메라의 YOLO 검출 결과와 LiDAR 측정 정보를 결합했습니다. 사람과 의자를 구분하고, 주행 경로를 기준으로 객체가 주행에 영향을 주는지 판단합니다.

1. RGB 카메라에서 YOLOv8n으로 객체를 검출합니다.
2. 검출 영역과 카메라 시야각, TF를 사용해 LiDAR 측정과 대응시킵니다.
3. 장애물 위치 정보를 생성하고 Nav2 Costmap에 전달합니다.
4. 경로상 사람 감지 시 Semantic Navigation Proxy가 주행을 일시 중단하고 경고 신호를 전달합니다.
5. 안전 조건이 충족되면 남은 경로에 대한 주행을 재개합니다.

현재 설정은 CPU 추론, 입력 크기 320, 사람 Confidence 0.35 및 의자 0.30을 사용합니다. 주행 경로 주변의 장애물 여부를 바탕으로 추론 요청을 제어하는 Inference Gate도 구성되어 있습니다.

관련 구현: [Semantic Perception](src/pinky_semantic_perception/), [Semantic Navigation Proxy](src/pinky_navigation/semantic_nav/)

## 자동 도킹

Nav2의 지도 기반 위치 접근과 카메라 기반 마커 인식을 결합하여 도킹 작업을 구성했습니다.

### ArUco 자세 추정

- 체커보드 기반 Camera Calibration으로 내부 파라미터와 렌즈 왜곡 계수를 계산합니다.
- ArUco Marker의 네 모서리와 실제 크기, 카메라 보정값을 이용해 SolvePnP로 상대 자세를 추정합니다.
- 저장된 Reference Pose와 현재 Marker Pose를 비교할 수 있는 오차 계산 및 필터링 모듈을 구현했습니다.
- Reprojection Error, Pose Quality, 검출 유효 시간으로 마커 관측값을 검증합니다.

### 현재 실행 방식

현재 `docking_monitor.launch.py`는 Nav2 접근, ArUco 최초 인식 확인 후 초음파 거리값에 따라 직선 후진 및 정지를 수행합니다. 초음파 센서값의 중앙값 필터링과 연속 샘플 확인, 센서 타임아웃 및 전체 도킹 타임아웃을 적용합니다. 별도의 자세 오차 기반 도킹 제어 및 IR 제어 모듈도 저장소에 포함되어 있지만, 현재 launch의 주 제어기는 `UltrasonicDockingController`입니다.

관련 구현: [ArUco 및 도킹 모듈](src/pinky_docking/), [카메라 보정 및 기준 자세 저장 도구](aruco_marker/)

## 기술 스택

| 구분 | 기술 |
| --- | --- |
| Robot Middleware | ROS 2 Jazzy, rclpy, TF2 |
| Navigation | SLAM Toolbox, AMCL, Nav2, RViz2 |
| Computer Vision | OpenCV, ArUco, SolvePnP, YOLOv8 |
| Sensor Fusion | RGB Camera, 2D LiDAR, Ultrasonic |
| Language | Python, XML, YAML, CMake |
| Robot | Pinky Mobile Robot |

## 프로젝트 구조

| 경로 | 역할 |
| --- | --- |
| [`src/pinky_navigation/`](src/pinky_navigation/) | Nav2 설정, 지도, Keepout Filter, FMS 작업 실행 및 Semantic Navigation |
| [`src/pinky_semantic_perception/`](src/pinky_semantic_perception/) | YOLO 검출, 카메라·LiDAR 융합, 장애물 정보 및 경고 신호 |
| [`src/pinky_docking/`](src/pinky_docking/) | ArUco 자세 추정, 도킹 접근 및 제어 |
| [`src/pinky_interfaces/`](src/pinky_interfaces/) | 도킹 오차 메시지 및 Pinky 서비스 정의 |
| [`fms_msgs/`](fms_msgs/) | FMS 관련 ROS 2 메시지 정의 |
| [`aruco_marker/`](aruco_marker/) | 체커보드 카메라 보정 및 도킹 기준 자세 저장 도구 |

## 빌드 및 실행 방법

ROS 2 Jazzy, colcon, Nav2를 준비하고 Pinky 환경에서 필요한 외부 패키지를 설치합니다. 도킹 launch가 사용하는 `pinky_sensor_adc`는 별도로 준비해야 합니다.

저장소 루트에서 실행합니다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --base-paths src fms_msgs
source install/setup.bash
```

| 기능 | 실행 명령 |
| --- | --- |
| FMS 연동 및 Nav2 주행 | `ros2 launch pinky_navigation fms_bringup.launch.xml` |
| 지도 생성 | `ros2 launch pinky_navigation map_building.launch.xml` |
| 카메라·LiDAR 장애물 인식 | `ros2 launch pinky_semantic_perception perception.launch.xml` |
| 자동 도킹 | `ros2 launch pinky_docking docking_monitor.launch.py` |

### 환경 설정 및 제한 사항

- 실기에서 ROS_DOMAIN_ID, 카메라·LiDAR·오도메트리 토픽과 TF를 로봇 환경에 맞게 설정해야 합니다.
- Semantic Perception launch의 `model` 및 `yolo_python`에 실제 모델 파일과 Python 경로를 지정합니다. Nav2 실행 시 인지 launch가 포함될 수 있으므로 중복 실행하지 않도록 확인합니다.
- 카메라 위치, 렌즈 및 초음파 센서 배치가 바뀌면 [도킹 설정](src/pinky_docking/config/)과 거리 기준을 다시 검증해야 합니다.
- `aruco_marker/` 보정 및 기준 자세 저장 스크립트는 현재 삭제된 `pinky_aruco_lcd`, `aruco_viewer` 모듈을 각각 참조하므로 별도 의존성 정리가 필요합니다.
- 실기 주행 및 도킹은 주변 환경과 로봇 정지 기능을 확인한 상태에서 테스트합니다.
