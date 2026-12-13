#include <cstdio>
#include <csignal>
#include <cstdint>
#include <unistd.h>
#include "RF24/RF24.h"

const uint8_t RF_CHANNEL = 76;
const uint8_t HERON_SIGNAL = 0xA5;
const uint8_t RF_ADDRESS[5] = {'H', 'E', 'R', 'O', 'N'};
const uint8_t CE_PIN = 22;
const uint8_t CSN_PIN = 8;

volatile sig_atomic_t heron_present = 0;

void on_heron_found(int) { heron_present = 1; }
void on_heron_lost(int) { heron_present = 0; }

int main()
{
    RF24 radio(CE_PIN, CSN_PIN);
    if (!radio.begin())
    {
        perror("Failed to initialize RF24");
        return 1;
    }

    radio.setChannel(RF_CHANNEL);
    radio.setDataRate(RF24_250KBPS);
    radio.setPALevel(RF24_PA_LOW);
    radio.setPayloadSize(1);
    radio.openWritingPipe(RF_ADDRESS);
    radio.stopListening();

    struct sigaction found{};
    found.sa_handler = on_heron_found;
    sigemptyset(&found.sa_mask);
    sigaction(SIGUSR2, &found, nullptr);

    struct sigaction lost{};
    lost.sa_handler = on_heron_lost;
    sigemptyset(&lost.sa_mask);
    sigaction(SIGUSR1, &lost, nullptr);

    if (fork() == 0)
    {
        char *argv[] = {(char *)"python3", (char *)"-u",
                        (char *)"yolo_heron.py", nullptr};
        execv("/usr/bin/python3", argv);
        perror("execv");
        _exit(127);
    }

    while (true)
    {
        if (heron_present)
        {
            uint8_t payload = HERON_SIGNAL;
            bool ok = radio.write(&payload, sizeof(payload));
            printf("%s\n", ok ? "Sent" : "Send failed");
            fflush(stdout);
            usleep(100000); // send every 100 ms while the heron is present
        }
        else
        {
            pause(); // chill loop: sleep until SIGUSR2 wakes us
        }
    }
}
