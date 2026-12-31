"""Why a task or a job does not go on to a status: which statement would pick its row, and which condition stops it.

``book`` holds what the map fixes once per dump; ``conditions`` works one statement's conditions out on the rows
read; ``fit`` says of a SELECT, by caller, whether it would pick the row now.  No table, status or place of PanDA's
code is named in this package except the entities' own key and status columns (:mod:`.entity`).
"""
