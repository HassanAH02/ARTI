# Demo rehearsal script (about 7 minutes)

**Before you start:** in VS Code's terminal (Ctrl+`) run
`.venv\Scripts\python -m streamlit run app.py`, then open `docs\presentation\index.html` in the
browser and press **F** for full screen. Keep the app in a second browser tab.
Press **N** on any slide to see the speaker notes.

| Time | Who | Show | Say (short) |
|---|---|---|---|
| 0:00 | Hassan | Slide 1 (title) | "We are Team 2. Our project, Ghost Booking Detector, adds AI to the room-booking app we built in CSC-305. Topic: AI for Education." |
| 0:20 | Hassan | Slide 2 (problem) | "Students can't find study rooms, yet booked rooms sit empty: ghost bookings. In our booking data 37 % of bookings were never used. A booking system knows a room is reserved, not whether it is used." |
| 0:50 | Hassan | Slide 3 (solution) | "Two models. Before a booking, the no-show predictor gives a risk so we can remind the student. After it, the occupancy detector reads CO2 and light to see if anyone came. Together: the ghost-booking audit." |
| 1:20 | Anas | Slide 4 (data) | "Two public CC BY datasets: 20,560 labelled sensor minutes from UCI and 119,390 hotel bookings from Kaggle, used as a proxy because no public study-room data exists." |
| 1:45 | Anas | Slide 5 (workflow), click through the 8 steps | Load + Validate, then "Clean: sensor glitches are filled by time interpolation; we removed leakage columns like reservation_status, which is the answer itself, and hotel-only fields like deposit type." Transform: CO2 trend, rolling light. |
| 2:40 | Salman | Slides 6 and 8 (exploration) | "Occupied minutes have 16 times more light and double the CO2. Rooms are empty 79 % of the time, so we use F1, not accuracy. Bookings made far ahead are skipped far more often; repeat users skip 16 % vs 38 %." |
| 3:20 | Mishary | Slide 7 (occupancy results) | "Four models, compared with leave-whole-days-out validation. Logistic regression won: F1 0.97 and 0.98 on two weeks it never saw. Light is the main signal." |
| 3:50 | Hilan | Slide 9 (no-show results) | "Trained on older bookings, tested on the newest 20 %. Random forest: AUC 0.77, catches 84 % of unused bookings. Good for reminders, never for penalties." |
| 4:20 | Turki | Slide 10 (audit replay) | Let the animation play. "One real week in room B-204: 11 ghost bookings, 16.5 kWh wasted, 4.3 hours of use with no booking." |
| 4:50 | Turki | **Switch to the app** | 1. *Data workflow* → choose **Dirty sample**: show the yellow warnings and the cleaning table. 2. Choose **Invalid file**: show the red message (no crash). 3. *No-show predictor* → set lead time 60 days, past cancellations 3 → risk goes up. 4. *Ghost booking audit* → show the totals and the chart. |
| 6:20 | Hassan | Slide 12 (limitations) | "One office, hotel proxy, synthetic demo schedule, AUC 0.77 drifts over time. No cameras, no personal data." |
| 6:45 | Hassan | Slides 13–14 | "Each of us built one part, as agreed by team vote (point to the team slide). Next: a pilot sensor in one study room and retraining on real campus bookings. Questions?" |

## Likely questions and short answers

1. **Why not deep learning?** Tabular data with about 10 features; logistic regression and tree
   models are standard, faster and explainable, and the course stresses the workflow.
2. **Isn't 98 % too good? Any leakage?** We checked: no time-of-day features, whole days held
   out in validation, and two test files recorded on other days. The task is physically easy:
   lights on means people.
3. **Why is the no-show model weaker?** Human behaviour is noisy, we removed hotel-only features
   on purpose, and we tested on future bookings.
4. **Why hotel data?** There is no public study-room booking dataset with outcomes. We kept only
   fields a campus booking also has and say so in the limitations.
5. **How would it run on campus?** A cheap CO2/light sensor per room sends readings to the
   CSC-305 database; the audit runs nightly; high-risk bookings get a reminder.
6. **Privacy?** No cameras, no microphones, no personal data; predictions only trigger
   reminders, never penalties.
7. **What did you do vs. the AI tool?** See the AI usage report: we chose the problem and scope,
   built the CSC-305 system it extends, directed and corrected the AI, and tested it on our own
   laptop. Each member can explain their module.
8. **What does F1 / ROC AUC mean?** F1 balances catching the positives (recall) and being right
   when you flag one (precision). AUC is the chance the model ranks a random positive above a
   random negative: 0.5 is a coin flip, 1.0 is perfect.
