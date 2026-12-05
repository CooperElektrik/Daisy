#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include "esp_camera.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// AI-Thinker ESP32-CAM pinout
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

static constexpr uint8_t I2C_SDA_PIN = 15;
static constexpr uint8_t I2C_SCL_PIN = 14;
static constexpr uint8_t PCA9685_ADDR = 0x40;
static constexpr uint32_t SERIAL_BAUD = 921600;
static const uint8_t FRAME_MAGIC[4] = {0xAA, 0x55, 0xAA, 0x55};

// 4-servo spherical animatronic eye channel designation
enum EyeChannel : uint8_t {
  CH_EYE_X = 0,      // Eyeball horizontal (yaw)
  CH_EYE_Y = 1,      // Eyeball vertical (pitch)
  CH_LID_UPPER = 2,  // Upper eyelid
  CH_LID_LOWER = 3,  // Lower eyelid
};

class ServoController {
public:
  static constexpr uint8_t NUM_CHANNELS = 4;
  static constexpr uint16_t SERVO_MIN_TICKS = 102;  // ~500 us at 50 Hz (12-bit)
  static constexpr uint16_t SERVO_MAX_TICKS = 492;  // ~2400 us at 50 Hz (12-bit)
  static constexpr float DEFAULT_ANGLE = 90.0f;

  explicit ServoController(uint8_t addr = PCA9685_ADDR) : pwm_(addr) {
    for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
      angles_[i] = DEFAULT_ANGLE;
    }
  }

  void begin() {
    pwm_.begin();
    pwm_.setPWMFreq(50);
    delay(10);
  }

  static float clampAngle(float deg) {
    if (deg < 0.0f) return 0.0f;
    if (deg > 180.0f) return 180.0f;
    return deg;
  }

  static uint16_t angleToTicks(float deg) {
    float clamped = clampAngle(deg);
    float ratio = clamped / 180.0f;
    return static_cast<uint16_t>(
        SERVO_MIN_TICKS + ratio * (SERVO_MAX_TICKS - SERVO_MIN_TICKS) + 0.5f);
  }

  void setImmediate(uint8_t ch, float deg) {
    if (ch >= NUM_CHANNELS) return;
    float clamped = clampAngle(deg);
    pwm_.setPWM(ch, 0, angleToTicks(clamped));
    angles_[ch] = clamped;
  }

  void moveSmooth(uint8_t ch, float targetDeg, float stepDeg = 2.0f,
                  uint16_t stepDelayMs = 20) {
    if (ch >= NUM_CHANNELS) return;
    float target = clampAngle(targetDeg);
    float current = angles_[ch];
    if (stepDeg <= 0.0f) stepDeg = 1.0f;

    if (fabsf(target - current) < 0.01f) {
      setImmediate(ch, target);
      return;
    }

    float dir = (target > current) ? 1.0f : -1.0f;
    while (fabsf(target - current) > stepDeg) {
      current += dir * stepDeg;
      setImmediate(ch, current);
      delay(stepDelayMs);
    }
    setImmediate(ch, target);
    delay(stepDelayMs);
  }

  void movePoseSmooth(const float targets[NUM_CHANNELS], float stepDeg = 2.0f,
                      uint16_t stepDelayMs = 20) {
    if (stepDeg <= 0.0f) stepDeg = 1.0f;
    float clamped[NUM_CHANNELS];
    for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
      clamped[ch] = clampAngle(targets[ch]);
    }

    while (true) {
      bool anyMoved = false;
      for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
        float current = angles_[ch];
        float diff = clamped[ch] - current;
        if (fabsf(diff) > stepDeg) {
          float dir = (diff > 0.0f) ? 1.0f : -1.0f;
          setImmediate(ch, current + dir * stepDeg);
          anyMoved = true;
        } else if (fabsf(diff) >= 0.01f) {
          setImmediate(ch, clamped[ch]);
          anyMoved = true;
        }
      }
      if (!anyMoved) break;
      delay(stepDelayMs);
    }
    for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
      setImmediate(ch, clamped[ch]);
    }
    delay(stepDelayMs);
  }

  void moveAllSmooth(float targetDeg, float stepDeg = 2.0f,
                     uint16_t stepDelayMs = 20) {
    float targets[NUM_CHANNELS];
    for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
      targets[ch] = targetDeg;
    }
    movePoseSmooth(targets, stepDeg, stepDelayMs);
  }

  void releaseAll() {
    for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
      pwm_.setPWM(ch, 0, 0);
    }
  }

  float getAngle(uint8_t ch) const {
    if (ch >= NUM_CHANNELS) return 0.0f;
    return angles_[ch];
  }

  void runFullRangeSweep(uint8_t ch = 0) {
    if (ch >= NUM_CHANNELS) return;
    Serial.printf("SWEEP_START ch=%u\n", ch);
    const float waypoints[] = {0.0f, 180.0f, 0.0f, 90.0f};
    for (float wp : waypoints) {
      moveSmooth(ch, wp);
      Serial.printf("ANGLE %.0f\n", wp);
      if (wp != 90.0f) delay(300);
    }
    Serial.println("SWEEP_DONE");
  }

  void runAllSweep() {
    Serial.println("SWEEP_ALL_START");
    const float waypoints[] = {0.0f, 180.0f, 0.0f, 90.0f};
    for (float wp : waypoints) {
      moveAllSmooth(wp);
      Serial.printf("ANGLE %.0f\n", wp);
      if (wp != 90.0f) delay(300);
    }
    Serial.println("SWEEP_ALL_DONE");
  }

private:
  Adafruit_PWMServoDriver pwm_;
  float angles_[NUM_CHANNELS];
};

static ServoController servos(PCA9685_ADDR);
static bool pcaReady = false;
static bool cameraReady = false;
static bool streamEnabled = false;
static String cmdBuffer;

static bool initCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_CIF;
    config.jpeg_quality = 16;
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
  } else {
    config.frame_size = FRAMESIZE_QVGA;
    config.jpeg_quality = 18;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("CAM_ERR:0x%x\n", err);
    return false;
  }
  Serial.println("CAM_OK");
  return true;
}

static bool scanI2C() {
  bool foundTarget = false;
  uint8_t count = 0;
  Serial.println("I2C_SCAN_START");
  for (uint8_t addr = 1; addr < 127; ++addr) {
    Wire.beginTransmission(addr);
    uint8_t err = Wire.endTransmission();
    if (err == 0) {
      Serial.printf("I2C_DEV 0x%02X\n", addr);
      ++count;
      if (addr == PCA9685_ADDR) {
        foundTarget = true;
      }
    }
  }
  if (count == 0) {
    Serial.println("I2C_SCAN_EMPTY");
  }
  if (!foundTarget) {
    Serial.printf("PCA9685 NOT FOUND at 0x%02X\n", PCA9685_ADDR);
  } else {
    Serial.printf("PCA9685 FOUND at 0x%02X\n", PCA9685_ADDR);
  }
  return foundTarget;
}

static void printHelp() {
  Serial.println("Commands (CH0=EYE_X, CH1=EYE_Y, CH2=LID_UPPER, CH3=LID_LOWER):");
  Serial.println("  SWEEP                  - Run 0->180->0->90 sweep on ch 0");
  Serial.println("  SWEEP ALL              - Synchronized 0->180->0->90 sweep on ch 0-3");
  Serial.println("  SET <ch> <deg>         - Smoothly move ch (0-3) to deg (0-180)");
  Serial.println("  POSE <d0> <d1> <d2> <d3> - Smoothly move ch 0-3 together");
  Serial.println("  FAST <d0> <d1> <d2> <d3> - Immediately set ch 0-3 (for Python streaming)");
  Serial.println("  STREAM ON|OFF          - Start/stop binary JPEG frame stream");
  Serial.println("  SCAN                   - Scan I2C bus");
  Serial.println("  STATUS                 - Print current channel angles");
  Serial.println("  OFF                    - Release all PWM channels");
  Serial.println("  HELP                   - Show this help");
}

static bool parseFourAngles(const char *args, float out[ServoController::NUM_CHANNELS]) {
  return sscanf(args, "%f %f %f %f", &out[0], &out[1], &out[2], &out[3]) == 4;
}

static void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;

  String upper = line;
  upper.toUpperCase();

  if (upper == "SWEEP") {
    if (!pcaReady) {
      Serial.println("ERR PCA9685 not initialized");
      return;
    }
    servos.runFullRangeSweep(0);
  } else if (upper == "SWEEP ALL") {
    if (!pcaReady) {
      Serial.println("ERR PCA9685 not initialized");
      return;
    }
    servos.runAllSweep();
  } else if (upper.startsWith("SET ")) {
    if (!pcaReady) {
      Serial.println("ERR PCA9685 not initialized");
      return;
    }
    int ch = -1;
    float deg = -1.0f;
    if (sscanf(line.c_str() + 4, "%d %f", &ch, &deg) == 2 &&
        ch >= 0 && ch < ServoController::NUM_CHANNELS) {
      servos.moveSmooth(static_cast<uint8_t>(ch), deg);
      Serial.printf("OK ch=%d deg=%.1f\n", ch, servos.getAngle(ch));
    } else {
      Serial.println("ERR usage: SET <ch 0-3> <deg 0-180>");
    }
  } else if (upper.startsWith("POSE ")) {
    if (!pcaReady) {
      Serial.println("ERR PCA9685 not initialized");
      return;
    }
    float targets[ServoController::NUM_CHANNELS];
    if (parseFourAngles(line.c_str() + 5, targets)) {
      servos.movePoseSmooth(targets);
      if (!streamEnabled) {
        Serial.printf("OK POSE %.1f %.1f %.1f %.1f\n",
                      servos.getAngle(0), servos.getAngle(1),
                      servos.getAngle(2), servos.getAngle(3));
      }
    } else if (!streamEnabled) {
      Serial.println("ERR usage: POSE <d0> <d1> <d2> <d3>");
    }
  } else if (upper.startsWith("FAST ")) {
    if (!pcaReady) {
      if (!streamEnabled) Serial.println("ERR PCA9685 not initialized");
      return;
    }
    float targets[ServoController::NUM_CHANNELS];
    if (parseFourAngles(line.c_str() + 5, targets)) {
      for (uint8_t ch = 0; ch < ServoController::NUM_CHANNELS; ++ch) {
        servos.setImmediate(ch, targets[ch]);
      }
      if (!streamEnabled) {
        Serial.printf("OK FAST %.1f %.1f %.1f %.1f\n",
                      servos.getAngle(0), servos.getAngle(1),
                      servos.getAngle(2), servos.getAngle(3));
      }
    } else if (!streamEnabled) {
      Serial.println("ERR usage: FAST <d0> <d1> <d2> <d3>");
    }
  } else if (upper == "STREAM ON") {
    if (!cameraReady) {
      Serial.println("ERR camera not initialized");
      return;
    }
    streamEnabled = true;
  } else if (upper == "STREAM OFF") {
    streamEnabled = false;
    Serial.println("OK STREAM_OFF");
  } else if (upper == "SCAN") {
    pcaReady = scanI2C();
    if (pcaReady) {
      servos.begin();
    }
  } else if (upper == "STATUS") {
    for (uint8_t i = 0; i < ServoController::NUM_CHANNELS; ++i) {
      Serial.printf("CH%u=%.1f%s", i, servos.getAngle(i),
                    (i + 1 < ServoController::NUM_CHANNELS) ? " " : "\n");
    }
  } else if (upper == "OFF") {
    servos.releaseAll();
    Serial.println("OK ALL_OFF");
  } else if (upper == "HELP") {
    printHelp();
  } else {
    Serial.printf("ERR unknown command: %s\n", line.c_str());
  }
}

static void pollSerialCommands() {
  while (Serial.available() > 0) {
    char c = static_cast<char>(Serial.read());
    if (c == '\r' || c == '\n') {
      if (cmdBuffer.length() > 0) {
        handleCommand(cmdBuffer);
        cmdBuffer = "";
      }
    } else if (cmdBuffer.length() < 64) {
      cmdBuffer += c;
    }
  }
}

void setup() {
  // Disable brownout detector to avoid false resets on shared USB 5V power
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  Serial.setRxBufferSize(1024);
  Serial.setTxBufferSize(4096);
  Serial.begin(SERIAL_BAUD);
  delay(200);
  Serial.println("\nESP32-CAM PCA9685 Servo Controller");

  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  pcaReady = scanI2C();
  cameraReady = initCamera();

  if (pcaReady) {
    servos.begin();
    for (uint8_t ch = 0; ch < ServoController::NUM_CHANNELS; ++ch) {
      servos.setImmediate(ch, 90.0f);
    }
    delay(500);
    servos.runAllSweep();
  }
  printHelp();
}

void loop() {
  pollSerialCommands();

  if (streamEnabled && cameraReady) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) {
      uint32_t len = static_cast<uint32_t>(fb->len);
      Serial.write(FRAME_MAGIC, sizeof(FRAME_MAGIC));
      Serial.write(reinterpret_cast<const uint8_t *>(&len), sizeof(len));

      // Write in chunks and service RX between chunks so FAST servo commands never stall
      static constexpr size_t TX_CHUNK = 1024;
      size_t offset = 0;
      while (offset < fb->len) {
        size_t n = fb->len - offset;
        if (n > TX_CHUNK) n = TX_CHUNK;
        Serial.write(fb->buf + offset, n);
        offset += n;
        pollSerialCommands();
      }
      esp_camera_fb_return(fb);
    }
  } else {
    delay(5);
  }
}
