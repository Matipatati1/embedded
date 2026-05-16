CC = gcc
CFLAGS = -Wall -O2
LIBS = -ltiff -lm

OBJ = main.o jpeg.o

all: jpeg

jpeg: $(OBJ)
	$(CC) $(CFLAGS) -o jpeg $(OBJ) $(LIBS)

main.o: main.c jpeg.h
	$(CC) $(CFLAGS) -c main.c

jpeg.o: jpeg.c jpeg.h
	$(CC) $(CFLAGS) -c jpeg.c

clean:
	rm -f *.o jpeg