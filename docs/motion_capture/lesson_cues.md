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
