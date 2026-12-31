// ESP32/Arduino motor controller for L298N/TB6612FNG drivers.
// Protocol: PC sends F|B|L|R|S|? + '\n'; MCU replies "OK <cmd> B0 C0 E0\n" or "HALT B1 C0 E0\n".
// Safety: verify pinout and test with wheels off the floor first.

// Motor direction pins (avoiding ESP32 boot-glitch strapping pins like GPIO 14/12/15)
const int L_FWD = 25;
const int L_BWD = 26;
const int R_FWD = 27;
const int R_BWD = 32;

// Optional PWM enable pins (set to -1 if ENA/ENB are jumpered HIGH on your driver)
const int L_PWM = 33;
const int R_PWM = 13;
const int MOTOR_DUTY = 140;           // 0..255 (~55% speed; keep it slow for BCI safety)

// Hardware safety sensor pins (active-low switches wired to GND; set to -1 if unused)
const int PIN_BUMPER = 18;            // front bump microswitch
const int PIN_CLIFF  = 19;            // IR cliff sensor output (LOW = drop detected)
const int PIN_ESTOP  = 21;            // physical NC/NO kill switch (LOW = halted)

const unsigned long TIMEOUT_MS  = 600;
const unsigned long DEADTIME_MS = 80; // brief stop before reversing motor polarity

unsigned long lastRx = 0;
char currentCmd = 'S';

bool readActiveLow(int pin) {
  return (pin >= 0) ? (digitalRead(pin) == LOW) : false;
}

void setMotorsRaw(int lf, int lb, int rf, int rb, int duty) {
  digitalWrite(L_FWD, lf);
  digitalWrite(L_BWD, lb);
  digitalWrite(R_FWD, rf);
  digitalWrite(R_BWD, rb);
  if (L_PWM >= 0) analogWrite(L_PWM, duty);
  if (R_PWM >= 0) analogWrite(R_PWM, duty);
}

void stopMotors() {
  setMotorsRaw(0, 0, 0, 0, 0);
  currentCmd = 'S';
}

void applyCommand(char cmd) {
  if (cmd == 'S') {
    stopMotors();
    return;
  }
  // Insert dead-time when changing between two active directions to protect H-bridge
  if (currentCmd != 'S' && currentCmd != cmd) {
    stopMotors();
    delay(DEADTIME_MS);
  }
  if (cmd == 'F')      setMotorsRaw(1, 0, 1, 0, MOTOR_DUTY);
  else if (cmd == 'B') setMotorsRaw(0, 1, 0, 1, MOTOR_DUTY);
  else if (cmd == 'L') setMotorsRaw(0, 1, 1, 0, MOTOR_DUTY * 3 / 4);
  else if (cmd == 'R') setMotorsRaw(1, 0, 0, 1, MOTOR_DUTY * 3 / 4);
  currentCmd = cmd;
}

void replyStatus(bool halted, char cmd, bool bump, bool cliff, bool estop) {
  if (halted) {
    Serial.print("HALT");
  } else {
    Serial.print("OK ");
    Serial.print(cmd);
  }
  Serial.print(" B"); Serial.print(bump ? 1 : 0);
  Serial.print(" C"); Serial.print(cliff ? 1 : 0);
  Serial.print(" E"); Serial.println(estop ? 1 : 0);
}

void setup() {
  Serial.begin(115200);
  int outPins[] = {L_FWD, L_BWD, R_FWD, R_BWD};
  for (int p : outPins) pinMode(p, OUTPUT);
  if (L_PWM >= 0) pinMode(L_PWM, OUTPUT);
  if (R_PWM >= 0) pinMode(R_PWM, OUTPUT);

  int inPins[] = {PIN_BUMPER, PIN_CLIFF, PIN_ESTOP};
  for (int p : inPins) {
    if (p >= 0) pinMode(p, INPUT_PULLUP);
  }
  stopMotors();
  lastRx = millis();
}

void loop() {
  const bool bump  = readActiveLow(PIN_BUMPER);
  const bool cliff = readActiveLow(PIN_CLIFF);
  const bool estop = readActiveLow(PIN_ESTOP);

  // Hardware-priority safety check runs every cycle
  if (cliff || estop || (bump && currentCmd == 'F')) {
    stopMotors();
  }

  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r' || c == ' ') {
      continue;  // line endings must not refresh the watchdog
    }
    if (c == '?') {
      lastRx = millis();
      bool halted = cliff || estop;
      replyStatus(halted, currentCmd, bump, cliff, estop);
    } else if (c == 'F' || c == 'B' || c == 'L' || c == 'R' || c == 'S') {
      lastRx = millis();
      bool blocked = cliff || estop || (bump && c == 'F');
      if (blocked) {
        stopMotors();
        replyStatus(true, 'S', bump, cliff, estop);
      } else {
        applyCommand(c);
        replyStatus(false, currentCmd, bump, cliff, estop);
      }
    }
    // Unknown or corrupt bytes are ignored and do not refresh lastRx.
  }

  if (millis() - lastRx > TIMEOUT_MS) {
    stopMotors();
  }
}
