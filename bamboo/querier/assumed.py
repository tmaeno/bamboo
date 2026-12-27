"""The assumptions of the querier's own that its readings rest on, each in whole sentences.

A claim that rests on one stands only where the output contract lists its key (positive.LISTED; design 3.15.144): from
v0.10.16 on the first four, from v0.10.17 on the fifth, from v0.10.18 on the sixth and from v0.10.19 on the seventh (the eighth and the ninth are not listed); the
three on the log files and the one on a setting for what is read from a day on.
The sentences are what is asked of the one who can say whether they hold, and an answer is given for the very words:
so a text that changes needs a new answer, and a test holds each to its hash.

What the map's records rest on has its text with the map (its tables of premise texts).  These speak of what no code
shows: the files, the machines, the values and the connections that the code runs with."""

from __future__ import annotations

from collections.abc import Mapping

#: a line that the code came to print is still in its file, or in the one a rotation made of it (design 3.15.139)
LINES_KEPT = "log-lines-not-lost"
#: the machines asked are every one that ran the services
MACHINES_LISTED = "log-machines-listed"
#: an identity is printed as its digits (design 3.15.143)
ID_DIGITS = "row-ids-as-digits"
#: else another run's commit would let the row go, and another's write could stand between a run's own and what it did
#: next
ONE_RUN = "one-run-a-connection"
#: of two lines in one file the one that stands first was written first (design 3.15.145); that the code opens each file
#: to append is not in it
LINES_IN_ORDER = "log-lines-in-order"
#: a run whose write raised printed no line past it, and its def may go on to a commit (design 3.15.147)
RAISED_DID_NOTHING = "failed-statement-changes-nothing"
#: a process may be started with the recording of a job's status switched off (design 3.15.149).  Its words name a time,
#: and the answer speaks of the settings up to when it was given: for rows read later, ask whether one has changed
RECORDING_ON = "job-status-recording-on"
#: how a transaction ended is told by the cursor's own line of it, which the code's one way to end a transaction makes it
#: write; and that the setting of what is printed was the widest (design "any-column", d3).  Neither is listed yet
END_LINES_TELL, ALL_IS_PRINTED = "transaction-ends-as-printed", "row-writes-all-printed"
#: the tables that RAISED_DID_NOTHING's words name
RAISED_TABLES = frozenset({"jedi_tasks", "jobsdefined4", "jobsactive4", "jobsarchived4", "jobsarchived",
                           "tasks_statuslog", "jobs_statuslog"})  # fmt: skip

TEXTS: Mapping[str, str] = {
    LINES_KEPT: "Where a process of panda_httpd.service, panda_daemon.service or panda_jedi.service comes to a "
                "statement that prints a line through a logger whose file is under /var/log/panda, and the logger's "
                "level lets the line through, the line is written to that file whole, and it stays there, or in the "
                "file that a rotation makes of it, for as long as that one is kept.  So making the line's message, and "
                "making the logger it goes through, raises no error; no write of it fails, for want of room or "
                "otherwise; a process is not stopped between the database's commit of its transaction and the line "
                "that the code prints next after it; and neither a rotation nor another process that writes the same "
                "file removes a line, cuts one or writes over one.",
    MACHINES_LISTED: "The machines whose log files are searched for a question are every machine on which a process of "
                     "panda_httpd.service, panda_daemon.service or panda_jedi.service ran in the time that the search "
                     "covers.  They are the machines that the PanDA server gives a request to list log files to: those "
                     "that reported themselves alive to it within the hour before the request.",
    ID_DIGITS: "A value by which PanDA takes a row of the database by its identity is a whole number, or a text that "
               "spells it by its decimal digits alone, with no leading zero; so where the code prints it as it is, the "
               "text begins with those digits.",
    ONE_RUN: "While a run's transaction is open, from its first statement to its commit or rollback, no other run "
             "executes a statement on that run's database connection.  A run is one execution of a function of PanDA, "
             "with all that it calls.",
    LINES_IN_ORDER: "The PanDA log directory /var/log/panda on each machine lies on a local file system that appends "
                    "as POSIX says, and apart from logrotate's rotation and compression nobody edits, rewrites or "
                    "reorders the files in it.",
    RAISED_DID_NOTHING: "Where a process of PanDA runs an SQL statement that writes JEDI_Tasks, jobsDefined4, "
                        "jobsActive4, jobsArchived4, ATLAS_PANDAARCH.jobsArchived, TASKS_STATUSLOG or JOBS_STATUSLOG "
                        "by a cursor's execute (not executemany), and that execute raises an error, nothing that the "
                        "statement did can be committed afterwards: Oracle, the database that production runs on, "
                        "rolls back all effects of a statement that causes an error, and the driver raises an error "
                        "only where the statement failed or where its connection can no longer commit.  This takes "
                        "for granted that no connection by which PanDA writes those tables commits by itself after "
                        "each statement (autocommit) or has a call timeout set.  It says nothing of a statement "
                        "whose execute returned, nor of what the statements before it changed.",
    RECORDING_ON: "On every machine that runs the PanDA server or JEDI for ATLAS, every process that may change "
                  "a job's status has record_statuschange = True in the panda_server.cfg it was started with, "
                  "and has had it since 2026-12-23 00:00 UTC. So a job's status changed by code that calls "
                  "record_job_status_change with its default arguments leaves a row in jobs_StatusLog, or the "
                  "transaction is not committed.",
    END_LINES_TELL: "Where a process of PanDA wrote rows of JEDI_Tasks, jobsDefined4, jobsActive4, jobsArchived4 or "
                    "ATLAS_PANDAARCH.jobsArchived and its log has a line \"row write end\" with the name of that "
                    "transaction, the transaction was committed if the line says commit, and undone if it says rollback, "
                    "before the line was written and after every line \"row write\" that has the same name.  So no "
                    "such transaction is ended but by the methods _commit and _rollback of PanDA's database proxy, not "
                    "by a call on the connection itself nor by a statement that ends one, and no two transactions "
                    "whose lines are kept at one time on one machine have the same name.",
    ALL_IS_PRINTED: "On every machine that runs the PanDA server or JEDI for ATLAS, every process that may write a task "
                    "or a job was started, since the code that has the setting row_write_log runs there, with no other "
                    "value for it than \"all\", its default.",
}  # fmt: skip
