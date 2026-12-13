// Heron Patrol - BAREBONES waypoint loop, with RF sleep cycle
// Kept: GPS position, compass heading, distance to waypoint,
// simple proportional steering, cruise control + smooth accel.
// Removed: GPS lock gate, start calibration offset, start bearing
// check/anchor, open-loop startup maneuver, corner transition,
// cross-track + heading-to-leg steering, pure-pursuit lookahead,
// dead reckoning, steering slew ramp, slow legs,
// reverse recovery, wheel aim test, heading logs.
// Added back 2026-11-23: cruise control + smooth accel, and the
// RF sleep cycle below. Added back 2026-11-25: calibrated compass
// values from the calibration run, and a TEST_WITHOUT_RF toggle.
// The stuck detector / powertrain restart was added 2026-11-25
// and then REMOVED 2026-11-26 at Nicholas's request. No resetting
// in this version, the serial log just prints the ESC value so
// he can see if something is tripping it back to neutral.
// Add the rest back one at a time, only after this completes a loop.
//
// --- RF SLEEP CYCLE ---
// Toggle for testing without the RF module / Pi sender.
// TEST_WITHOUT_RF = true: skip sleep and the 0xA5 check entirely,
// run the patrol straight away. Set it to false for the real
// Heron Patrol run, so the car only drives on a real heron signal.
const bool TEST_WITHOUT_RF = true;
// The car sleeps in power-down mode and wakes on the watchdog
// every 8 seconds to check the radio. On a wake, ONLY the radio
// kicks on, for 500 ms. GPS, compass, servos and ESC stay off,
// they are not even initialised until a valid signal arrives.
// It only drives if it hears the correct single-byte signal
// from the Pi. Otherwise it goes straight back to sleep.
// After a patrol it checks the signal again: still present means
// run another loop, gone means back to sleep.
// Caveat: the GPS and compass modules have no power-switch pin
// in this wiring, so they still draw their idle current from
// the supply. This code keeps them uninitialised and untalked-to
// on a wake, it cannot cut their physical power. Cutting that
// would need a MOSFET / switched power line, not code alone.
//
// Wiring I picked, using pins that are free right now:
//   Servo (steering) pin 3, ESC pin 6, GPS + compass I2C A4/A5.
//   NRF24L01: CE 9, CSN 10, MOSI 11, MISO 12, SCK 13,
//   VCC 3.3V (NOT 5V), GND.
//   Pins 11/12/13 are the Uno hardware SPI pins, they are fixed.
//   CE 9 and CSN 10 were free. CSN 10 is also the SPI SS pin,
//   which must be an output in SPI master mode anyway.
//
// Pi sender must match this exactly:
//   Address "HERON" (5 bytes), channel 76, 250 kbps,
//   1-byte payload, value 0xA5, sent repeatedly while a heron
//   is detected. Any other byte is ignored, so a stray radio
//   packet from something else cannot wake the car into driving.
//   Needs the TMRh20 RF24 library installed in the Arduino IDE.

#include <Servo.h>
#include <Wire.h>
#include <math.h>
#include <SPI.h>
#include <RF24.h>
#include <avr/sleep.h>
#include <avr/wdt.h>
#include <avr/power.h>
#include <avr/interrupt.h>
#include "coordinates.h"

// --- RF (NRF24L01, Pi YOLO heron signal) ---
const uint8_t RF_CE_PIN = 9;
const uint8_t RF_CSN_PIN = 10;
const uint8_t RF_CHANNEL = 76;
const uint8_t HERON_SIGNAL = 0xA5; // single byte, the only valid signal
const byte RF_ADDRESS[5] = {'H', 'E', 'R', 'O', 'N'};
const unsigned long RF_LISTEN_MS = 500; // how long to listen per wake
RF24 radio(RF_CE_PIN, RF_CSN_PIN);
bool radioPresent = false;

// Watchdog interrupt, wakes the CPU from power-down sleep.
// Empty on purpose: waking up is the whole job.
ISR(WDT_vect) { }

// Sleep for 8 seconds in power-down mode, woken by the watchdog.
// The watchdog is set to interrupt-only, not reset, so the sketch
// resumes right after sleep_cpu() instead of restarting.
void enterSleep8s() {
  Serial.flush();
  radio.powerDown();
  // Everything except the watchdog is off while asleep:
  // ADC, SPI (radio bus) and TWI (GPS/compass bus) all powered down.
  // Only SPI is re-enabled on wake, because the radio check needs
  // it. TWI stays off until a patrol starts, see runPatrol().
  power_adc_disable();
  power_spi_disable();
  power_twi_disable();

  MCUSR &= ~(1 << WDRF);
  WDTCSR |= (1 << WDCE) | (1 << WDE);
  // WDIE = interrupt, WDP3 + WDP0 = 8 s timeout, WDE = 0 (no reset)
  WDTCSR = (1 << WDIE) | (1 << WDP3) | (1 << WDP0);

  set_sleep_mode(SLEEP_MODE_PWR_DOWN);
  sleep_enable();
  sleep_bod_disable();
  sei();
  sleep_cpu(); // asleep here until the watchdog fires
  sleep_disable();

  // Wake: only SPI back on, for the radio check. ADC on too,
  // it is cheap and millis/analog need it. TWI stays off.
  power_spi_enable();
  power_adc_enable();
  wdt_disable();
}

// Listen for listenMs and return true only if the exact heron byte
// arrives. Any other byte is drained and ignored.
// This is the ONLY thing that runs on a wake: radio power-up,
// listen, radio power-down. No GPS, no compass, no servos.
bool checkHeronSignal(unsigned long listenMs) {
  if (!radioPresent) return false;
  radio.powerUp();
  radio.startListening();
  unsigned long start = millis();
  while (millis() - start < listenMs) {
    if (radio.available()) {
      uint8_t b = 0;
      radio.read(&b, sizeof(b));
      if (b == HERON_SIGNAL) return true; // radio stays up for the patrol
    }
  }
  radio.powerDown(); // no signal: radio off again, straight back to sleep
  return false;
}

// --- GPS (SAM-M10Q over I2C) ---
const uint8_t GPS_I2C_ADDR = 0x42;
#define NMEA_BUFFER_SIZE 90
char nmeaBuffer[NMEA_BUFFER_SIZE];
uint8_t nmeaIndex = 0;
int32_t xValE7 = 0;
int32_t yValE7 = 0;

Path path;
Servo motorDriver;
Servo myservo;

// --- Steering ---
// Measured: higher Servo.write() turns RIGHT, lower turns LEFT.
const int STR_MIN = 70;
const int STR_CENTER = 95;
const int STR_MAX = 130;
const int escPin = 6;
const int servoPin = 3;

// --- Cruise control + smooth accel ---
// Proportional control on GPS speed, with a rate limit on driveValue
// so throttle ramps up smoothly instead of jumping. That rate limit
// is the smooth accel: without it, several fixes worth of "too slow"
// pile up before speed feedback catches up, and the car overshoots.
const int NEUTRAL_THROTTLE = 1500;
const int MAX_THROTTLE = 1750;
const int MIN_THROTTLE = 1540;
const double TARGET_SPEED = 1.5; // m/s
const double MAX_PLAUSIBLE_SPEED = 8.0;
const int MAX_THROTTLE_CHANGE_PER_UPDATE = 5;
double currentSpeedMs = 0.0; // from GPS RMC, knots * 0.514444
int driveValue = NEUTRAL_THROTTLE;

void updateCruiseControl(int activeMaxThrottle) {
  double error = TARGET_SPEED - currentSpeedMs;
  int throttleAdjustment = (int)(error * 20.0); // 1 m/s too slow = +20
  if (throttleAdjustment > MAX_THROTTLE_CHANGE_PER_UPDATE)
    throttleAdjustment = MAX_THROTTLE_CHANGE_PER_UPDATE;
  if (throttleAdjustment < -MAX_THROTTLE_CHANGE_PER_UPDATE)
    throttleAdjustment = -MAX_THROTTLE_CHANGE_PER_UPDATE;
  driveValue += throttleAdjustment;
  if (driveValue > activeMaxThrottle) driveValue = activeMaxThrottle;
  if (driveValue < MIN_THROTTLE) driveValue = MIN_THROTTLE;
  motorDriver.writeMicroseconds(driveValue);
}

void parkCar() {
  driveValue = NEUTRAL_THROTTLE;
  motorDriver.writeMicroseconds(NEUTRAL_THROTTLE);
  myservo.write(STR_CENTER);
  delay(200);
  motorDriver.detach();
  myservo.detach();
}

// --- ESC value print ---
// No stuck detector, no powertrain restart in this version.
// The serial log prints the ESC value on every GPS fix as
// "ESC: <value>", where 1500 is neutral and 2000 is full
// throttle. driveValue is in microseconds, same scale, so
// you can see directly if something is tripping it back
// to neutral (1500) while the car should be driving.

// --- Waypoint arrival ---
// 1.0 m, not 0.3 m: GPS noise alone can keep 0.3 m from ever triggering.
const double WAYPOINT_ARRIVAL_METERS = 1.0;

// --- Steering gain ---
// err > 0 means the waypoint is LEFT of the nose, so steer left
// (lower servo value). 0.4 deg of servo per deg of error, deadband 3 deg.
const double STEERING_KP = 0.4;
const double STEERING_DEADBAND_DEG = 3.0;

// --- Compass (QMC5883P on GY-273, I2C 0x2C) ---
const uint8_t COMPASS_I2C_ADDR = 0x2C;
const float MAG_OFFSET_X = -591.00f;
const float MAG_OFFSET_Y = 138.00f;
const float MAG_SCALE_X = 0.9509f;
const float MAG_SCALE_Y = 1.0544f;
const float COMPASS_DECLINATION_DEG = 7.5f;
const float COMPASS_HEADING_OFFSET_DEG = 178.0f;
const bool COMPASS_REVERSE = true;
const float COMPASS_SMOOTHING = 0.15f;

bool compassPresent = false;
bool compassHasSample = false;
float compassSmoothX = 0.0f, compassSmoothY = 0.0f;
unsigned long compassLastReadMs = 0;
unsigned long compassLastGoodMs = 0;
double compassHeadingDeg = 0.0;

double wrap360(double d) {
  while (d < 0.0) d += 360.0;
  while (d >= 360.0) d -= 360.0;
  return d;
}

// ---------- setup ----------
// Setup only initialises the radio. It does NOT touch GPS, compass,
// servos or ESC. Those are only initialised in runPatrol(), after
// a valid heron signal, so a wake-up listen is radio-only.

void setup() {
  Serial.begin(9600);

  if (TEST_WITHOUT_RF) {
    Serial.println(F("TEST MODE: no RF, patrol runs without 0xA5"));
  }

  radioPresent = radio.begin();
  if (radioPresent) {
    radio.setChannel(RF_CHANNEL);
    radio.setDataRate(RF24_250KBPS);
    radio.setPALevel(RF24_PA_LOW);
    radio.setPayloadSize(1);
    radio.openReadingPipe(1, RF_ADDRESS);
    radio.powerDown(); // stays off until a wake-up listen
    Serial.println(F("Radio ready: ch 76, addr HERON, 1-byte 0xA5"));
  } else {
    Serial.println(F("Radio NOT FOUND, car will never drive"));
  }

  Serial.println(F("Sleep cycle ready: wake every 8 s, drive only on 0xA5"));
}

// ---------- patrol ----------
// One full loop of the waypoints. Called only after the RF check.
// Returns early if the heron signal disappears between waypoints.

void runPatrol() {
  wdt_disable(); // watchdog must not fire during a patrol

  // First time anything other than the radio powers up:
  // I2C bus, compass, then GPS rate. Servos/ESC after that.
  power_twi_enable();
  Wire.begin();
#if defined(WIRE_HAS_TIMEOUT)
  Wire.setWireTimeout(3000, true);
#endif
  compassHasSample = false;
  compassPresent = compassInit();
  Serial.println(compassPresent ? F("Compass found") : F("Compass NOT FOUND"));
  sendUbxSetRate(100); // 10 Hz fixes
  delay(100);

  myservo.attach(servoPin);
  motorDriver.attach(escPin, 1000, 2000);
  driveValue = NEUTRAL_THROTTLE;
  motorDriver.writeMicroseconds(NEUTRAL_THROTTLE);
  delay(3000); // ESC arm
  Serial.println(F("--- Driving ---"));

  // Wait for the first real GPS fix, so point 0 is a real position.
  Serial.println(F("Waiting for first GPS fix..."));
  while (!getCurrentGPS()) { }
  Serial.println(F("First fix received"));

  path.setCurrentLocation(xValE7, yValE7);
  path.create_Path();
  path.calculate_distances();
  path.setGpsHeadingEnabled(false); // heading comes only from the compass

  for (int i = 1; i < path.numPoints(); i++) {
    bool reached = false;
    while (!reached) {
      compassUpdate();
      if (compassPresent && compassHasSample) {
        path.setHeadingFromCompass(compassHeadingDeg);
      }
      bool gotFix = getCurrentGPS();

      double dist = path.calculateCurrDistance(i);
      double err = path.steering_error(i); // + = waypoint is left of nose

      int steer = STR_CENTER;
      if (fabs(err) >= STEERING_DEADBAND_DEG) {
        steer = (int)(STR_CENTER - err * STEERING_KP);
        steer = constrain(steer, STR_MIN, STR_MAX);
      }
      myservo.write(steer);
      // Cruise control only runs on a real fix, so speed feedback is
      // real. Between fixes the ESC holds the last throttle command.
      if (gotFix) updateCruiseControl(MAX_THROTTLE);

      if (gotFix) {
        Serial.print(F("WP "));
        Serial.print(i + 1);
        Serial.print(F(" | Dist: "));
        Serial.print(dist, 2);
        Serial.print(F(" m | Err: "));
        Serial.print(err, 1);
        Serial.print(F(" deg | Steer: "));
        Serial.print(steer);
        Serial.print(F(" | Speed: "));
        Serial.print(currentSpeedMs, 2);
        Serial.print(F(" m/s | ESC: "));
        Serial.print(driveValue);
        Serial.print(F(" | Hdg: "));
        Serial.println(compassHeadingDeg, 1);
      }

      if (dist <= WAYPOINT_ARRIVAL_METERS) {
        Serial.print(F("--- Reached WP "));
        Serial.println(i + 1);
        reached = true;
      }
    }
  }
  Serial.println(F("--- ALL WAYPOINTS COMPLETED ---"));
}

// ---------- loop ----------
// Sleep, wake, radio-only check, drive only on the correct byte.
// Nothing else runs on a wake unless checkHeronSignal() returns true.

void loop() {
  if (TEST_WITHOUT_RF) {
    Serial.println(F("Test mode, no RF, running patrol"));
    runPatrol();
    parkCar();
    Serial.println(F("Parked, test mode, running again in 2 s"));
    delay(2000);
    return;
  }

  enterSleep8s();
  Serial.println(F("Woke up, radio only, checking..."));

  if (!checkHeronSignal(RF_LISTEN_MS)) {
    Serial.println(F("No heron signal, back to sleep"));
    return; // loop() runs again: sleep another 8 s
  }

  Serial.println(F("Heron signal 0xA5 received, running patrol"));
  runPatrol();
  parkCar();
  Serial.println(F("Parked, back to sleep cycle"));
}

// ---------- compass ----------

void compassConfigure() {
  Wire.beginTransmission(COMPASS_I2C_ADDR);
  Wire.write(0x0B);
  Wire.write(0x08); // +/-8 Gauss
  Wire.endTransmission();
  delay(20);
  Wire.beginTransmission(COMPASS_I2C_ADDR);
  Wire.write(0x0A);
  Wire.write(0xCF); // 200 Hz, continuous
  Wire.endTransmission();
  delay(20);
}

bool compassInit() {
  Wire.beginTransmission(COMPASS_I2C_ADDR);
  if (Wire.endTransmission() != 0) return false;
  compassConfigure();
  compassLastGoodMs = millis();
  return true;
}

bool compassReadRaw(int16_t &x, int16_t &y) {
  Wire.beginTransmission(COMPASS_I2C_ADDR);
  Wire.write(0x09); // status
  if (Wire.endTransmission(true) != 0) return false;
  if (Wire.requestFrom((int)COMPASS_I2C_ADDR, 1) != 1) return false;
  if (!(Wire.read() & 0x01)) return false;

  Wire.beginTransmission(COMPASS_I2C_ADDR);
  Wire.write(0x01); // X LSB
  if (Wire.endTransmission(true) != 0) return false;
  if (Wire.requestFrom((int)COMPASS_I2C_ADDR, 4) != 4) return false;
  uint8_t xl = Wire.read();
  uint8_t xh = Wire.read();
  uint8_t yl = Wire.read();
  uint8_t yh = Wire.read();
  x = (int16_t)((xh << 8) | xl);
  y = (int16_t)((yh << 8) | yl);
  return true;
}

void compassUpdate() {
  if (!compassPresent) return;
  if (Wire.available() > 0) return; // GPS bytes waiting, don't overwrite
  unsigned long now = millis();
  if (now - compassLastReadMs < 20) return;
  compassLastReadMs = now;

  int16_t x, y;
  if (!compassReadRaw(x, y)) return;
  compassLastGoodMs = now;

  float cx = ((float)x - MAG_OFFSET_X) * MAG_SCALE_X;
  float cy = ((float)y - MAG_OFFSET_Y) * MAG_SCALE_Y;
  if (!compassHasSample) {
    compassSmoothX = cx;
    compassSmoothY = cy;
    compassHasSample = true;
  } else {
    compassSmoothX += COMPASS_SMOOTHING * (cx - compassSmoothX);
    compassSmoothY += COMPASS_SMOOTHING * (cy - compassSmoothY);
  }

  double h = atan2(compassSmoothY, compassSmoothX) * 180.0 / PI;
  if (COMPASS_REVERSE) h = -h;
  h += COMPASS_HEADING_OFFSET_DEG + COMPASS_DECLINATION_DEG;
  compassHeadingDeg = wrap360(h);
}

// ---------- GPS: UBX rate + I2C NMEA ----------

void sendUbxSetRate(uint16_t measRateMs) {
  uint8_t payload[6];
  payload[0] = measRateMs & 0xFF;
  payload[1] = (measRateMs >> 8) & 0xFF;
  payload[2] = 1;
  payload[3] = 0;
  payload[4] = 1;
  payload[5] = 0;
  uint8_t msgClass = 0x06, msgId = 0x08, lenLSB = 6, lenMSB = 0;
  uint8_t ckA = 0, ckB = 0;
  uint8_t toChecksum[10] = {msgClass, msgId, lenLSB, lenMSB,
                            payload[0], payload[1], payload[2],
                            payload[3], payload[4], payload[5]};
  for (int i = 0; i < 10; i++) { ckA += toChecksum[i]; ckB += ckA; }
  Wire.beginTransmission(GPS_I2C_ADDR);
  Wire.write(0xB5); Wire.write(0x62);
  Wire.write(msgClass); Wire.write(msgId);
  Wire.write(lenLSB); Wire.write(lenMSB);
  for (int i = 0; i < 6; i++) Wire.write(payload[i]);
  Wire.write(ckA); Wire.write(ckB);
  Wire.endTransmission();
}

uint16_t i2cBytesAvailable() {
  Wire.beginTransmission(GPS_I2C_ADDR);
  Wire.write(0xFD);
  if (Wire.endTransmission(false) != 0) return 0;
  Wire.requestFrom((int)GPS_I2C_ADDR, 2);
  if (Wire.available() < 2) return 0;
  return ((uint16_t)Wire.read() << 8) | Wire.read();
}

void i2cRequestChunk(uint16_t maxBytes) {
  uint8_t chunkSize = (maxBytes > 32) ? 32 : (uint8_t)maxBytes;
  Wire.beginTransmission(GPS_I2C_ADDR);
  Wire.write(0xFF);
  Wire.endTransmission(false);
  Wire.requestFrom((int)GPS_I2C_ADDR, (int)chunkSize);
}

bool validateChecksum(const char *sentence) {
  if (sentence[0] != '$') return false;
  const char *star = strchr(sentence, '*');
  if (star == NULL || strlen(star) < 3) return false;
  byte checksum = 0;
  for (const char *p = sentence + 1; p < star; p++) checksum ^= (byte)*p;
  char hex[3] = {star[1], star[2], '\0'};
  return checksum == (byte)strtol(hex, NULL, 16);
}

int splitFields(char *sentence, char *fieldPtrs[], int maxFields) {
  int count = 0;
  char *p = sentence;
  fieldPtrs[count++] = p;
  while (*p != '\0' && count < maxFields) {
    if (*p == ',') { *p = '\0'; fieldPtrs[count++] = p + 1; }
    p++;
  }
  return count;
}

int32_t nmeaFieldToE7(const char *field) {
  uint32_t wholeMinutes = 0, fracMinutesE5 = 0, fracScale = 10000UL;
  bool seenDot = false;
  for (const char *p = field; *p != '\0'; p++) {
    if (*p == '.') { seenDot = true; continue; }
    if (*p < '0' || *p > '9') return 0;
    uint8_t digit = (uint8_t)(*p - '0');
    if (!seenDot) wholeMinutes = wholeMinutes * 10UL + digit;
    else if (fracScale > 0UL) { fracMinutesE5 += digit * fracScale; fracScale /= 10UL; }
  }
  uint32_t degrees = wholeMinutes / 100UL;
  uint32_t minutesE5 = (wholeMinutes % 100UL) * 100000UL + fracMinutesE5;
  return (int32_t)(degrees * 10000000UL + (minutesE5 * 10UL) / 6UL);
}

// RMC: position + speed (field 7, knots). GGA/sat/HDOP parsing
// removed, barebones only needs a fix, not fix quality.
bool parseRMC(char *sentence) {
  if (strncmp(sentence, "$GNRMC", 6) != 0 && strncmp(sentence, "$GPRMC", 6) != 0) return false;
  if (!validateChecksum(sentence)) return false;
  char *fields[9];
  int n = splitFields(sentence, fields, 9);
  if (n < 8) return false;
  if (strlen(fields[3]) == 0 || strlen(fields[5]) == 0) return false;

  int32_t parsedYE7 = nmeaFieldToE7(fields[3]);
  int32_t parsedXE7 = nmeaFieldToE7(fields[5]);
  if (fields[4][0] == 'S') parsedYE7 = -parsedYE7;
  if (fields[6][0] == 'W') parsedXE7 = -parsedXE7;

  double parsedSpeed = (strlen(fields[7]) > 0) ? atof(fields[7]) * 0.514444 : 0.0;
  if (parsedSpeed < 0.0 || parsedSpeed > MAX_PLAUSIBLE_SPEED) return false;

  xValE7 = parsedXE7;
  yValE7 = parsedYE7;
  currentSpeedMs = parsedSpeed;
  path.updateFromGPS(xValE7, yValE7, currentSpeedMs, 0.0, false);
  return true;
}

bool getCurrentGPS() {
  uint16_t available = i2cBytesAvailable();
  bool gotFix = false;
  while (available > 0) {
    if (Wire.available() == 0) {
      i2cRequestChunk(available);
      if (Wire.available() == 0) break;
    }
    char inChar = (char)Wire.read();
    available--;
    if (inChar == (char)0xFF) continue;
    if (inChar == '\n') {
      nmeaBuffer[nmeaIndex] = '\0';
      nmeaIndex = 0;
      if (parseRMC(nmeaBuffer)) gotFix = true;
    } else if (inChar != '\r') {
      if (inChar >= 32 && inChar <= 126) {
        if (nmeaIndex < NMEA_BUFFER_SIZE - 1) nmeaBuffer[nmeaIndex++] = inChar;
        else nmeaIndex = 0;
      }
    }
  }
  return gotFix;
}
