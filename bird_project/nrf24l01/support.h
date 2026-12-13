// support.h - macOS stub for the elmot nrf24l01 C driver.
// A Mac has no SPI bus or GPIO pins, so this does NOT talk to a real
// nRF24L01. It lets the code compile and run on macOS for development:
// every SPI byte is printed, and reads return 0xFF.
// For real hardware, use the Linux/Raspberry Pi support.h on the Pi.

#ifndef __SUPPORT_H
#define __SUPPORT_H

#include <stdint.h>
#include <stdio.h>
#include <time.h>

static inline void nRF24_CE_L(void) { printf("[nrf24 stub] CE low\n"); }
static inline void nRF24_CE_H(void) { printf("[nrf24 stub] CE high\n"); }
static inline void nRF24_CSN_L(void) { printf("[nrf24 stub] CSN low\n"); }
static inline void nRF24_CSN_H(void) { printf("[nrf24 stub] CSN high\n"); }

static inline uint8_t nRF24_LL_RW(uint8_t data)
{
    printf("[nrf24 stub] SPI TX 0x%02X -> RX 0xFF (no hardware)\n", data);
    return 0xFF;
}

static inline void Delay_ms(uint32_t ms)
{
    struct timespec ts = {.tv_sec = ms / 1000,
                          .tv_nsec = (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

#endif // __SUPPORT_H
