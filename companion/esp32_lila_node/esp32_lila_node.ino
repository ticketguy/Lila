/*
 * esp32_lila_node.ino — LilaHub Companion Node for ESP32 / Pico W
 *
 * Exposes Close (No-Internet LAN) POST /cmd on port 8780 and optionally polls
 * a Far Pure-C11 `lila-relay` server when outside local Wi-Fi.
 */

#include <WiFi.h>
#include <WebServer.h>
#include <HTTPClient.h>

const char* WIFI_SSID   = "YOUR_WIFI_SSID";
const char* WIFI_PASS   = "YOUR_WIFI_PASSWORD";
const char* NODE_ID     = "esp32-desk";
const char* RELAY_URL   = ""; /* Optional: e.g. "http://your-vps:8790" */
const char* RELAY_TOKEN = ""; /* Optional Bearer token */

WebServer server(8780);
const int LED_PIN = 2;

String runAction(const String& body) {
  if (body.indexOf("\"ping\"") >= 0) {
    return "{\"ok\":true,\"node_id\":\"" + String(NODE_ID) + "\",\"pong\":true}";
  }
  if (body.indexOf("\"led_on\"") >= 0) {
    digitalWrite(LED_PIN, HIGH);
    return "{\"ok\":true,\"led\":\"on\"}";
  }
  if (body.indexOf("\"led_off\"") >= 0) {
    digitalWrite(LED_PIN, LOW);
    return "{\"ok\":true,\"led\":\"off\"}";
  }
  return "{\"ok\":true,\"node_id\":\"" + String(NODE_ID) + "\",\"rssi\":" + String(WiFi.RSSI()) + "}";
}

void handleCmd() {
  String body = server.arg("plain");
  server.send(200, "application/json", runAction(body));
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(500);
  Serial.print("Lila Node LAN IP: ");
  Serial.println(WiFi.localIP());
  server.on("/cmd", HTTP_POST, handleCmd);
  server.begin();
}

unsigned long lastPoll = 0;
void loop() {
  server.handleClient();
  if (strlen(RELAY_URL) > 0 && millis() - lastPoll > 1500) {
    lastPoll = millis();
    HTTPClient http;
    http.begin(String(RELAY_URL) + "/relay/poll/" + NODE_ID);
    if (strlen(RELAY_TOKEN) > 0) http.addHeader("Authorization", String("Bearer ") + RELAY_TOKEN);
    int code = http.GET();
    if (code == 200) {
      String cmd = http.getString();
      String rep = runAction(cmd);
      HTTPClient post;
      post.begin(String(RELAY_URL) + "/relay/reply/" + NODE_ID);
      post.addHeader("Content-Type", "application/json");
      if (strlen(RELAY_TOKEN) > 0) post.addHeader("Authorization", String("Bearer ") + RELAY_TOKEN);
      post.POST(rep);
      post.end();
    }
    http.end();
  }
}
