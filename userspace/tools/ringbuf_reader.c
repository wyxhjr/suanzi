// SPDX-License-Identifier: GPL-2.0
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <getopt.h>

struct suanzi_sample {
	uint64_t timestamp;
	uint32_t model_id;
	int32_t features[8];
	int32_t output[2];
	uint32_t label;
	uint32_t context;
};

#define SHADOW_INVALID 0x7fffffff
/* CSV writer prints NA when shadow output is invalid. */

static volatile sig_atomic_t exiting;
static size_t max_samples = 100;
static size_t sample_count;
static FILE *outf;

static void handle_signal(int sig)
{
	(void)sig;
	exiting = 1;
}

static int handle_event(void *ctx, void *data, size_t data_sz)
{
	struct suanzi_sample *s = data;
	double f0 = s->features[0] / 256.0;
	double f1 = s->features[1] / 256.0;
	double f2 = s->features[2] / 256.0;
	double f3 = s->features[3] / 256.0;
	double o0 = s->output[0] / 256.0;
	bool has_o1 = s->output[1] != SHADOW_INVALID;
	double o1 = has_o1 ? s->output[1] / 256.0 : 0.0;

	(void)ctx;
	(void)data_sz;

	if (outf) {
		if (has_o1) {
			fprintf(outf, "%llu,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%u\n",
				(unsigned long long)s->timestamp,
				s->model_id,
				f0, f1, f2, f3,
				o0, o1,
				s->label,
				s->context);
		} else {
			fprintf(outf, "%llu,%u,%.3f,%.3f,%.3f,%.3f,%.3f,NA,%u,%u\n",
				(unsigned long long)s->timestamp,
				s->model_id,
				f0, f1, f2, f3,
				o0,
				s->label,
				s->context);
		}
		fflush(outf);
	} else {
		if (has_o1) {
			printf("ts=%llu model=%u f=[%.2f %.2f %.2f %.2f] out=[%.2f %.2f] label=%u\n",
			       (unsigned long long)s->timestamp, s->model_id,
			       f0, f1, f2, f3, o0, o1, s->label);
		} else {
			printf("ts=%llu model=%u f=[%.2f %.2f %.2f %.2f] out=[%.2f NA] label=%u\n",
			       (unsigned long long)s->timestamp, s->model_id,
			       f0, f1, f2, f3, o0, s->label);
		}
	}

	sample_count++;
	if (sample_count >= max_samples)
		exiting = 1;

	return 0;
}

static void usage(const char *prog)
{
	fprintf(stderr, "Usage: %s --map <pinned_map> [--count N] [--out file]\n", prog);
}

int main(int argc, char **argv)
{
	const char *map_path = NULL;
	const char *out_path = NULL;
	int map_fd;
	struct ring_buffer *rb = NULL;
	int opt;

	static struct option long_opts[] = {
		{"map", required_argument, NULL, 'm'},
		{"count", required_argument, NULL, 'c'},
		{"out", required_argument, NULL, 'o'},
		{0, 0, NULL, 0},
	};

	while ((opt = getopt_long(argc, argv, "m:c:o:", long_opts, NULL)) != -1) {
		switch (opt) {
		case 'm':
			map_path = optarg;
			break;
		case 'c':
			max_samples = strtoul(optarg, NULL, 10);
			break;
		case 'o':
			out_path = optarg;
			break;
		default:
			usage(argv[0]);
			return 1;
		}
	}

	if (!map_path) {
		usage(argv[0]);
		return 1;
	}

	if (out_path) {
		outf = fopen(out_path, "w");
		if (!outf) {
			perror("fopen");
			return 1;
		}
		fprintf(outf, "timestamp,model_id,f0,f1,f2,f3,o0,o1,label,context\n");
	}

	signal(SIGINT, handle_signal);
	signal(SIGTERM, handle_signal);

	map_fd = bpf_obj_get(map_path);
	if (map_fd < 0) {
		fprintf(stderr, "Failed to open map %s: %s\n", map_path, strerror(errno));
		return 1;
	}

	rb = ring_buffer__new(map_fd, handle_event, NULL, NULL);
	if (!rb) {
		fprintf(stderr, "Failed to create ring buffer: %s\n", strerror(errno));
		close(map_fd);
		return 1;
	}

	while (!exiting) {
		int err = ring_buffer__poll(rb, 100);
		if (err < 0 && err != -EINTR) {
			fprintf(stderr, "ring_buffer__poll: %d\n", err);
			break;
		}
	}

	ring_buffer__free(rb);
	close(map_fd);
	if (outf)
		fclose(outf);

	return 0;
}
