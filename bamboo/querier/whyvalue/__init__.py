"""Why a column of a task or a job holds the value its row was written with: the line of PanDA's code that put it, the
formula there, the conditions round it, and what each input held, as far as the rows at hand show it.

``make`` lists, once per pin, every line that puts a column (:mod:`.places`, :mod:`.opennames`, :mod:`.items`) into a
:class:`~.book.Book`; ``answer`` narrows the lines of one column by the row (:mod:`.which`) and says each that is left
(:mod:`.say`).  Where more than one is left, all are given.  An input that is not at hand is named so, never guessed.

PanDA's own classes and its small pure helpers are loaded from the pin (:mod:`.panda`), so it runs in a process of its
own.  The defs that put values are read, not run.
"""
