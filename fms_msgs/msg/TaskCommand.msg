# Receive-only task. execute must be false. This message does not start Nav2.
string task_id
string robot_id
string task_type
string map_id
string map_revision
string goal_label
geometry_msgs/Point start
geometry_msgs/Point goal
fms_msgs/Waypoint[] waypoints
# Optional opaque metadata. The robot does not verify this value.
string payload_hash
string command_id
# Canonical JSON whose structured fields must match this message.
string canonical_payload
bool execute
