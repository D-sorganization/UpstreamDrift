# Build a Lesson From Local Video

Choose a video in **Video Analyzer**. Under **Controls**, open **Lesson cues**. This editor works before pose estimation. It pauses the main player and starts a separate, muted preview.

1. Scrub to a position and select **Add cue**. Name it, record what you saw and write a short practice instruction.
2. Scrub ahead and choose **End here** to create an interval. Choose a speed and select **Loop cue**. The browser seeks back to the start on its playback clock. Decoding latency and screen refresh can affect the boundaries. Use **Still here** to replace the interval with one position.
3. Add another cue. The strip beneath the video shows the positions on the recording clock. Select a cue in **Teaching order**, then move it earlier or later to change the order of the lesson. Undo a removal before the next edit or selection.
4. Choose **Use this position** to return to the main player at the preview time. Closing the editor keeps the lesson for the selected video on this page.

## Save and Reopen

- **Save lesson** downloads a JSON file with the ordered cues, a video fingerprint, byte count and duration. The fingerprint uses Web Crypto locally, reading the clip in 8 MiB chunks. This requires a browser with a secure context. Changing a filename is fine. Editing or transcoding the video changes the fingerprint.
- **Save handout** produces plain text in teaching order even if file matching is unavailable. It includes times, observations and practice instructions. Review these for personal information before sharing.
- **Load lesson** checks the file and video before offering to replace the current cues. Save a copy first. Selecting a new clip or leaving the page clears unsaved work.

Times refer to the video as played. Slow-motion recordings can have a different time scale from the swing itself. The lesson holds up to 40 cues. Each title can contain 80 characters and each note 800.

## From a Traced Point to a Lesson

In **Video Analyzer**, choose a short local clip. On phones, open
**Controls** first. The **Local review** section displays the main
player time in seconds. These tools run locally. The separate analysis
action sends the file to the analysis service.

1. Open [Trace motion](video_tracing.md). Pause on the clubhead and
   wait for the image to settle. Mark a point with a tap, or use the
   arrow keys and Enter. Choose **Use this position** to move the main
   player to that time. **Close tracing** keeps your marks without
   moving the main player.
2. Open [Compare positions](position_comparison.md) and pin A. Scrub
   forward, pin B and compare the two with the wipe or blend control.
   Choose **Use position B** to return at the second position. Swapping
   A and B also swaps which time each button uses.
3. Open **Lesson cues**, choose **Add cue**, and name what the player
   should look for. Close the lesson, reopen the trace, and jump back
   with **Previous mark**. Use that position to add another cue.
4. Compare the displayed times and export the lesson. The main player
   uses the preview time in seconds. The display and saved trace marks
   round to milliseconds. Two player times can decode to the same
   frame. A video position alone cannot establish ball contact.

**Detail Lens** operates directly on the main player, so moving through
the video there also moves the player. [Compare Videos](paired_video.md)
uses separate clocks for two recordings. Closing the comparison leaves
the main clock in place.

Export the marks, comparison image and lesson before changing clips or
leaving. New files start with empty drafts. If the original player
cannot seek to a chosen time, the preview stays open to let you retry.
