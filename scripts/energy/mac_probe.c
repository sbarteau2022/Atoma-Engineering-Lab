// What energy counters a user (not root) can read on this Mac (packet ENERGY-1,
// ONE_MIND.md §8.4.80). Run on GitHub's hosted M1 (.github/workflows/energy-m1.yml),
// never on the owner's Mac. Prints what each source read, or why it could not.
//
// Sources tried:
//   1. proc_pid_rusage(..., RUSAGE_INFO_V6) ri_energy_nj (public libproc), for this
//      process and for a child of the same user, across a busy second.
//   2. IOReport "Energy Model" channels (private /usr/lib/libIOReport.dylib, the
//      counters macmon and asitop read without sudo), across one second.
//   3. kern.hv_vmm_present and hw.model, to say whether this is a virtual machine.
//
// Provenance: written in this repository, 2026-12-28. The IOReport entry points are
// the ones declared by vladkens/macmon (src/sources.rs, MIT) and tlkh/asitop; no code
// is carried. Build: clang -O1 -o mac_probe mac_probe.c -framework CoreFoundation
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <errno.h>
#include <libproc.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void busy(double seconds) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    volatile uint64_t x = 1;
    for (;;) {
        for (int i = 0; i < 1000000; i++) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        clock_gettime(CLOCK_MONOTONIC, &b);
        if ((b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9 >= seconds) break;
    }
}

static int energy_of(pid_t pid, uint64_t *nj) {
    struct rusage_info_v6 ri;
    memset(&ri, 0, sizeof ri);
    int r = proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&ri);
    if (r != 0) return r;
    *nj = ri.ri_energy_nj;
    return 0;
}

static void rusage_probe(void) {
    uint64_t a = 0, b = 0;
    int r = energy_of(getpid(), &a);
    if (r != 0) { printf("rusage self: refused, proc_pid_rusage returned %d (errno %d)\n", r, errno); return; }
    busy(1.0);
    energy_of(getpid(), &b);
    printf("rusage self: ri_energy_nj before %llu after %llu, delta %llu nJ over a busy second\n",
           (unsigned long long)a, (unsigned long long)b, (unsigned long long)(b - a));
    pid_t child = fork();
    if (child == 0) { busy(3.0); _exit(0); }
    usleep(200000);
    uint64_t c0 = 0, c1 = 0;
    int r0 = energy_of(child, &c0);
    usleep(1000000);
    int r1 = energy_of(child, &c1);
    if (r0 || r1) printf("rusage child: refused (%d, %d), errno %d\n", r0, r1, errno);
    else printf("rusage child: delta %llu nJ over one second of a busy child of the same user\n",
                (unsigned long long)(c1 - c0));
    kill(child, SIGKILL);
    waitpid(child, NULL, 0);
}

typedef CFDictionaryRef (*CopyChannelsInGroup)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
typedef void *(*CreateSubscription)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*CreateSamples)(void *, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*CreateSamplesDelta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int64_t (*SimpleGetIntegerValue)(CFDictionaryRef, int32_t);
typedef CFStringRef (*ChannelGetString)(CFDictionaryRef);

static void cfprint(const char *label, CFStringRef s) {
    char buf[256] = "(none)";
    if (s) CFStringGetCString(s, buf, sizeof buf, kCFStringEncodingUTF8);
    printf("%s%s", label, buf);
}

static void ioreport_probe(void) {
    void *h = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
    if (!h) { printf("ioreport: not loaded: %s\n", dlerror()); return; }
    CopyChannelsInGroup copy = (CopyChannelsInGroup)dlsym(h, "IOReportCopyChannelsInGroup");
    CreateSubscription sub = (CreateSubscription)dlsym(h, "IOReportCreateSubscription");
    CreateSamples samples = (CreateSamples)dlsym(h, "IOReportCreateSamples");
    CreateSamplesDelta delta = (CreateSamplesDelta)dlsym(h, "IOReportCreateSamplesDelta");
    SimpleGetIntegerValue value = (SimpleGetIntegerValue)dlsym(h, "IOReportSimpleGetIntegerValue");
    ChannelGetString name = (ChannelGetString)dlsym(h, "IOReportChannelGetChannelName");
    ChannelGetString unit = (ChannelGetString)dlsym(h, "IOReportChannelGetUnitLabel");
    ChannelGetString group = (ChannelGetString)dlsym(h, "IOReportChannelGetGroup");
    if (!copy || !sub || !samples || !delta || !value || !name || !unit || !group) {
        printf("ioreport: a symbol is missing\n");
        return;
    }
    CFDictionaryRef chans = copy(CFSTR("Energy Model"), NULL, 0, 0, 0);
    if (!chans) { printf("ioreport: no Energy Model group\n"); return; }
    CFArrayRef list = CFDictionaryGetValue(chans, CFSTR("IOReportChannels"));
    printf("ioreport: Energy Model channels: %ld\n", list ? (long)CFArrayGetCount(list) : -1L);
    CFMutableDictionaryRef want = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, chans);
    CFMutableDictionaryRef subbed = NULL;
    void *s = sub(NULL, want, &subbed, 0, NULL);
    if (!s || !subbed) { printf("ioreport: subscription refused\n"); return; }
    CFDictionaryRef a = samples(s, subbed, NULL);
    busy(1.0);
    CFDictionaryRef b = samples(s, subbed, NULL);
    if (!a || !b) { printf("ioreport: no samples\n"); return; }
    CFDictionaryRef d = delta(a, b, NULL);
    CFArrayRef items = d ? CFDictionaryGetValue(d, CFSTR("IOReportChannels")) : NULL;
    long n = items ? (long)CFArrayGetCount(items) : -1L;
    printf("ioreport: delta channels: %ld\n", n);
    for (long i = 0; i < n; i++) {
        CFDictionaryRef c = CFArrayGetValueAtIndex(items, i);
        int64_t v = value(c, 0);
        cfprint("ioreport:   ", group(c));
        cfprint(" / ", name(c));
        cfprint(" [", unit(c));
        printf("] %lld over a busy second\n", (long long)v);
    }
}

int main(void) {
    char model[128] = "";
    size_t len = sizeof model;
    sysctlbyname("hw.model", model, &len, NULL, 0);
    int vmm = -1;
    len = sizeof vmm;
    int r = sysctlbyname("kern.hv_vmm_present", &vmm, &len, NULL, 0);
    printf("machine: hw.model %s, kern.hv_vmm_present %d (sysctl %d), uid %d\n", model, vmm, r, (int)getuid());
    rusage_probe();
    ioreport_probe();
    return 0;
}
