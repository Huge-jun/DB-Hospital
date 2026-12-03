# Explicit authorization to execute one task that was previously stored by
# TaskCommand. payload_hash is retained only as optional opaque metadata.
string execution_request_id
string task_id
string robot_id
string payload_hash
builtin_interfaces/Time requested_at
