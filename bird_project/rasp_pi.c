#include <signal.h>
#include <stdio.h>
#include <unistd.h>
#include "nrf24l01/nrf24.h"

void send_rf(int signo)
{
}

int main()
{
    signal(SIGCHLD, send_rf);
    if (fork() == 0)
    {
        if (execv("/yolo_demo.py", NULL) == -1)
        {
            perror("execv");
        }
    }

    return 0;
}