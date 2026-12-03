std_msgs/Header header
bool detected
# Desired final base_link pose expressed in the current base_link frame.
bool goal_pose_valid
float64 goal_x
float64 goal_y
float64 goal_yaw_rad

# Complete filtered solvePnP observation (OpenCV optical frame).
float64 marker_tvec_x
float64 marker_tvec_y
float64 marker_tvec_z
float64 marker_rvec_x
float64 marker_rvec_y
float64 marker_rvec_z
float64 marker_center_x_px
float64 marker_center_y_px
float64[8] marker_corners_px
float64 marker_area_px2
float64 reprojection_error_px
float64 pose_quality
float64 marker_bearing_rad
float64 marker_base_x
float64 marker_base_y

# Translation-only differences between the current marker position and the
# saved reference marker position in base_link. error_x is left/right and
# error_z is forward/back. Marker orientation remains available above.
float64 error_x
float64 error_z
float64 error_yaw_deg
float64 center_error_x_px
