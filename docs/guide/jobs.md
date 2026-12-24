# Following and stopping a job

Analyzing, rendering and checking mutes run as jobs, one at a time. The **Jobs** tab lists them: the running
one first, then the ones waiting, then the finished ones. The review page shows the same card while a job of
that film is waiting or running; **Show steps** opens the step list there.

## The steps

A job lists the steps it will run with the options you chose. Each one is waiting, running, done or skipped,
with how long it took and, where there is something to tell, a result such as "228 mutes". A step is skipped
when it turns out not to be needed: a stereo film has no dialogue channel to listen to, and a film analyzed
before is not transcribed again.

Shortcuts are named: "kept from the last job" when the film's sound was already decoded, "picture copied" when
only mutes or subtitles changed since the last render, or "picture made again" with the reason.

Tap a job to see its steps and its log.

## Percentage and time left

Steps count by how long they usually take, so listening to a film weighs more than saving the review. A step
that cannot report how far it is moves on with the clock and waits at 90% of its share.

The time left appears once there is something to base it on:

- **"about 12 min left"**: the running step has been measured, and the steps after it were timed in earlier
  jobs on this machine.
- **"about 12 min left in this step"**: the steps after it have never been timed here, for example in the
  first render.
- nothing: too early to tell.

The times are kept in `job-times.json` in the config folder. Films under five minutes and steps that took a
shortcut are not counted.

## Cancel

**Cancel** stops a job. A waiting job goes at once; for a running one the app asks first. Everything it
started (ffmpeg, Whisper) is ended, its temporary files, half-decoded sound and the
unfinished copy are deleted, and the next job
starts.

- The original film is never touched.
- An earlier clean copy stays: a render only replaces it when the new one is complete.
- A cancelled analysis leaves an earlier review as it was.
- Mutes that *Repair mutes first* had already corrected stay corrected in the review.
- [Automatic analysis](auto.md) does not start a film again after you cancelled it. Press **Analyze** yourself
  when you want it after all.

Closing the app also stops the running job.
