# Compare Video Positions

Choose a local swing video in **Video Analyzer**. Open **Controls** on small screens and select **Compare positions**. The tool pauses the main player. It runs locally without an analysis request.

1. Choose a view with the camera fixed on a tripod. Pause at the first position and select **Pin A**.
2. Seek to the second position and select **Pin B**. The 10 ms controls change the requested time. Two nearby requests can display the same decoded frame.
3. Drag the divider across the image or use the **Wipe position** slider. In **Blend**, the slider controls the opacity of B over A. At 0% it shows A alone.
4. Name the positions and select **Save PNG** to keep both stills and the current composite. Use **Change A** or **Change B** to replace one image. **Swap A and B** swaps the labels and reverses the signed interval.
5. Save before replacing the clip or leaving the page. Closing the comparison keeps the pair for the current clip. **Clear pair** removes the local selection.

The displayed interval is player time B minus player time A, in milliseconds. The images are decoded at the requested player positions and scaled proportionally to a maximum long edge of 1,440 pixels. Camera motion, stabilization, zoom, lens distortion or perspective can create an apparent displacement. This view does not estimate lengths, angles, impact time or force. The PNG includes the clip images and labels you selected. Treat it as sensitive coaching material.
