**Data limitations**
* The occupancy data comes from **one office room in Belgium over about three weeks**
  (UCI Occupancy Detection). Campus study rooms are bigger, have different ventilation and more
  people, so the model must be re-checked with a few days of labelled campus data before use.
* Light is the strongest signal. A sunny room with lights off, or students studying with lights
  off, will confuse the model. CO2 helps but reacts slowly.
* The no-show model is trained on **hotel bookings** (Hotel Booking Demand dataset), the closest
  large public dataset of room bookings with known outcomes. Hotels are not study rooms: lead
  times are longer and the reasons for cancelling differ. We only use features that also exist
  on campus and removed hotel-only ones (deposit type, sales channel) even though they were the
  strongest predictors, so the scores are lower but the model is honest about what transfers.
* The campus booking schedule in the audit demo is **synthetic** (made up for the demo). Its
  booking details are random, so the no-show risk there does not "know" which bookings are ghosts.

**Model limitations**
* Occupancy: about 1-3 % of minutes are wrong, mostly at the moment people arrive or leave.
  One cross-validation fold (a day with only a few occupied minutes) scored much lower, which
  shows the model is less reliable on quiet days.
* No-show: ROC AUC ≈ 0.77 on the newest bookings. Useful for ranking risk, but many risky
  bookings will be used and some safe ones will not. Performance fell from validation to the
  newest bookings, showing behaviour drifts over time, so the model should be retrained each
  term.

**Ethics and privacy**
* No personal data is used: sensors measure the room (no cameras, no microphones), and the
  booking data has no names. A campus deployment must still tell students that room sensors
  exist.
* A no-show risk is a **prediction, not proof**. It should trigger a friendly reminder, never an
  automatic penalty. Students with irregular schedules (e.g. working students) could otherwise
  be treated unfairly.
* Energy waste figures use an assumed 1.5 kW per room (configurable in `config.yaml`).
