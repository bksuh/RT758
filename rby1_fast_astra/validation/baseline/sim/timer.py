from math import ceil
from time import monotonic


class DemoClock:
    def __init__(self,now=monotonic):
        self.now=now
        self.attempt=0
        self.deadline=None
        self.phase="practice"

    def start(self):
        if self.phase not in ("practice","ready") or self.attempt>=2:return
        self.attempt+=1
        self.phase="starting"

    def begin(self):
        if self.phase!="starting":return
        self.deadline=self.now()+120
        self.phase="running"

    def end(self):
        if self.phase=="running":self.phase="finished"

    def prepare(self):
        if self.phase=="finished" and self.attempt==1:self.phase="restoring"

    def update(self):
        if self.phase=="running" and self.now()>=self.deadline:self.end()

    def label(self):
        if self.phase=="running":
            sec=max(0,ceil(self.deadline-self.now()))
            return f"Attempt {self.attempt}/2     {sec//60}:{sec%60:02d}"
        if self.phase=="finished":return f"Attempt {self.attempt}/2 ended"
        if self.phase in ("restoring","starting"):return "Restoring the workbench"
        if self.phase=="ready":return "Attempt 2/2 ready"
        return "Practice     2 attempts x 2:00"


def make_panel(clock):
    import omni.ui as ui
    window=ui.Window("Demo timer",width=280,height=135)
    with window.frame:
        with ui.VStack(spacing=4):
            status=ui.Label(clock.label())
            with ui.HStack():
                start=ui.Button("Start attempt",clicked_fn=clock.start)
                end=ui.Button("End attempt",clicked_fn=clock.end)
            prepare=ui.Button("Prepare second attempt",clicked_fn=clock.prepare)
    def refresh():
        clock.update()
        status.text=clock.label()
        start.enabled=clock.phase in ("practice","ready")
        end.enabled=clock.phase=="running"
        prepare.enabled=clock.phase=="finished" and clock.attempt==1
    refresh()
    return window,refresh
