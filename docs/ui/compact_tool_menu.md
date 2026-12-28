# Compact Tool Menu

Video Analyzer, Golf Simulator and Swing Objective Lab use the shared
`ToolShell`. Below 1024 CSS pixels, choose **Tool Menu** in the header
to open the workspace links, tool description, steps and next action.
Use **Close Menu** or Escape to return to the workspace. Selecting a
standard step or its next action also closes the menu.

The current tool stays mounted while the navigation changes. A selected
video, an unsaved input and its position should survive resizing the window
or rotating a phone. Following a link to another tool still leaves the
current workspace. Primary actions and the reason for a disabled action
remain in the header.

On wider screens, the navigation rail and the next-step card appear in
their original locations. The rail remembers its collapsed state across
viewport changes while the tool is open.

## Review the Layout

1. At 320 px, open Video Analyzer, choose a local portrait video and pause
   after the first second. Open and dismiss the menu. Verify the playback
   time and keyboard focus.
2. Widen the same window to 1024 px and return to 390 px. Confirm that the
   recording remains in the player and that only one navigation surface
   is active at a time.
3. In Swing Objective Lab, check that Run Comparison can wrap below the
   title. In Golf Simulator, check that a disconnected status is visible
   before opening the menu.
4. Check the active step and action labels by keyboard, including links
   in a collapsed desktop rail. Disabled steps must remain unavailable.
