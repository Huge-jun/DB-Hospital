# Terminal result of a TaskExecute request.
# outcome: SUCCEEDED, FAILED, CANCELLED, REJECTED, or INTERRUPTED.
string execution_request_id
string task_id
string robot_id
string outcome
string reason
int32 completed_waypoint_count
builtin_interfaces/Time completed_at
