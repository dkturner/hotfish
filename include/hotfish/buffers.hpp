#ifndef INC_HOTFISH_BUFFERS_HPP
#define INC_HOTFISH_BUFFERS_HPP

#include <hotfish/hotfish.hpp>

namespace hotfish {

class TripleBuffer {
   public:
    struct Region {
        size_t offset;
        Semaphore* semaphore;
        uint64_t value;
    };

    TripleBuffer(ResourceGroup* rg, size_t size) {
        buffer = rg->allocateBuffer(3 * size);
        pageSize = size;
        for (int i = 0; i < 3; ++i) {
            regions.push_back(Region{
                .offset = pageSize * i,
                .semaphore = rg->createSemaphore(),
                .value = 0,
            });
        }
        index = -1;
    }

    inline Buffer* storage() { return buffer; }

    Region* next() {
        std::lock_guard g(lock);
        if (++index == 3) index = 0;
        return &regions[index];
    }

   private:
    Buffer* buffer;
    size_t pageSize;
    std::vector<Region> regions;
    std::mutex lock;
    std::atomic<int> index;
};

template <int FramesPerSecond = 240>
class Timer {
   public:
    typedef uint64_t tick_t;
    typedef std::chrono::high_resolution_clock clock_t;
    typedef std::chrono::time_point<clock_t> time_point_t;
    typedef std::chrono::duration<uint64_t, std::ratio<1, FramesPerSecond>>
        interval_t;
    static constexpr int framesPerSecond = FramesPerSecond;

    Timer() { start = clock_t::now(); }

    tick_t operator()() const {
        interval_t elapsed =
            std::chrono::duration_cast<interval_t>(clock_t::now() - start);
        return elapsed.count();
    }

    template <typename FloatType = float>
    FloatType seconds() const {
        return (*this)() * 1.0f / FramesPerSecond;
    }

   private:
    time_point_t start;
};

/**
 * A `TimedBuffer` is a producer-consumer buffer that's useful where the content
 * tagged with a specific timestamp. For example, this should be used when a
 * physics engine is generating state information ahead of time to avoid jitter.
 * The consumer (typically the drawing loop) will be provided the nearest frame
 * to its requested timestamp. In other respects this buffer acts like a typical
 * producer-consumer queue. It will block the producer if there is inadequate
 * buffer space for further frames, and block the consumer if there are no
 * frames available that match the requested criteria.
 */
template <typename Timer>
class TimedBuffer {
   public:
    typedef typename Timer::tick_t tick_t;

    /**
     * Allocates a buffer of `count` * `size` divided into `count` regions. For
     * best performance, `count` should be at least 5: two being used for
     * drawing, one being written to, one in the past, and one in the future.
     * The `timer` can be any resolution, but because the drawing loop will use
     * the "nearest frame", it's recommended to use a timer resolution of at
     * least twice the targeted frames-per-second to avoid perceptual jerkiness.
     */
    TimedBuffer(ResourceGroup* rg, const Timer& timer, size_t size,
                int count = 5)
        : timer(timer) {}

   private:
    Timer timer;
};

} // namespace hotfish

#endif // INC_HOTFISH_BUFFERS_HPP