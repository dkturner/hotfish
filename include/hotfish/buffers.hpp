// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0

/// @file
/// @brief Rotating and timestamped GPU buffer regions with timeline semaphore metadata.

#ifndef INC_HOTFISH_BUFFERS_HPP
#define INC_HOTFISH_BUFFERS_HPP

#include <condition_variable>
#include <mutex>
#include <deque>
#include <queue>
#include <hotfish/hotfish.hpp>

namespace hotfish {

/// Three fixed-size pages in one GPU buffer, with a timeline semaphore per page.
class TripleBuffer {
   public:
    /// A page of the rotating buffer and its current synchronization metadata.
    struct Region {
        /// Rotating buffer that owns this page.
        TripleBuffer* owner;
        /// Page start in bytes from the backing buffer's start.
        size_t offset;
        /// Timeline semaphore associated with this page.
        Semaphore* semaphore;
        /// Timeline value the caller tracks for reuse of the page.
        uint64_t value;

        /// View the page as a byte range in the backing buffer.
        inline operator BufferRegion () const {
            return BufferRegion {
                .buffer = owner->buffer,
                .byteOffset = offset,
                .byteSize = owner->pageSize,
            };
        }
    };

    /// Allocate three pages of size bytes and their timeline semaphores.
    TripleBuffer(ResourceGroup* rg, size_t size) {
        buffer = rg->allocateBuffer(3 * size);
        pageSize = size;
        for (int i = 0; i < 3; ++i) {
            regions.push_back(Region{
                .owner = this,
                .offset = pageSize * i,
                .semaphore = rg->createSemaphore(),
                .value = 0,
            });
        }
        index = -1;
    }

    /// Get the backing buffer containing all three pages.
    inline Buffer* storage() { return buffer; }

    /// Return the next page in cyclic order. The caller synchronizes reuse with its semaphore.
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

/**
 * A `TimedBuffer` is a producer-consumer buffer that's useful where the content
 * is tagged with a specific timestamp. For example, this should be used when a
 * physics engine is generating state information ahead of time to avoid jitter.
 * The consumer (typically the drawing loop) will be provided the nearest frame
 * to its requested timestamp. In other respects this buffer acts like a typical
 * producer-consumer queue. It will block the producer if there is inadequate
 * buffer space for further frames, and block the consumer if there are no
 * frames available that match the requested criteria.
 */
template <typename Timer = Timer<>>
class TimedBuffer {
   public:
    /// Timestamp in the units of the configured timer.
    typedef typename Timer::tick_t tick_t;

    /// Return the unsigned distance between two timestamps.
    inline static tick_t absdelta(tick_t a, tick_t b) {
        if (a > b)
            return a - b;
        return b - a;
    }

    /// Timestamped page and its current timeline semaphore state.
    struct Region {
        /// Timed buffer that owns this page.
        TimedBuffer* owner;
        /// Timestamp associated with the page contents.
        tick_t timestamp;
        /// Byte offset of the page in the backing buffer.
        size_t offset;
        /// Timeline semaphore that coordinates page reads and writes.
        Semaphore* semaphore;
        /// Current timeline value to wait on before using the page.
        uint64_t value;

        /// Compare in reverse timestamp order so the priority queue selects the oldest page first.
        inline bool operator<(const Region& right) const {
            return this->timestamp > right.timestamp;
        }

        /// View this page as a byte range in the backing buffer.
        inline operator BufferRegion () const {
            return BufferRegion {
                .buffer = owner->buffer,
                .byteOffset = offset,
                .byteSize = owner->pageSize,
            };
        }
    };

    /**
     * Allocates a buffer of `count` * `size` divided into `count` regions. For
     * best performance, `count` should be at least 5: two being used for
     * drawing, one being written to, one in the past, and one in the future.
     * The `timer` can be any resolution, but because the drawing loop will use
     * the nearest frame, it's recommended to use a timer resolution of at
     * least twice the targeted frames-per-second to avoid perceptual jerkiness.
     */
    TimedBuffer(ResourceGroup* rg, const Timer& timer, size_t size, int count = 5)
        : m_timer(timer) {
        buffer = rg->allocateBuffer(size * count);
        pageSize = size;
        lastPresented = 0;
        for (int i = 0; i < count; ++ i) {
            unused.push_back(Region {
                .owner = this,
                .timestamp = 0,
                .offset = i*size,
                .semaphore = rg->createSemaphore(),
                .value = 0,
            });
        }
    }

    /// Get the clock used to timestamp this buffer's pages.
    const Timer& timer() const {
        return m_timer;
    }

    /// Get the current tick from the buffer's clock.
    const tick_t now() const {
        return m_timer();
    }

    /// Get the backing buffer containing all pages.
    inline Buffer* storage() { return buffer; }

    /**
     * Acquire a buffer region for reading, closest to `desiredTime`. Any frames
     * as old or older than `earliestTime` will be ignored. Any frames in the
     * buffer that are older than the closest match to `desiredTime` will be
     * discarded and recycled.
     *
     * This function will block the CPU until a region of the buffer is available
     * for reading. However, "available for reading" does not necessarily mean that
     * writing to the buffer is complete. The reader MUST wait on the semaphore
     * associated with the region before actually reading bits. Generally this wait
     * happens asynchronously on the GPU.
     *
     * Once the reader has finished with the frame, it MUST signal the semaphore to
     * `Region::value` + 1, increment the value, and then return the region to the
     * buffer with `TimedBuffer::endRead`. Idiomatically:
     *
     * \code
     * auto region = buffer.beginRead(buffer.now());
     * drawContext->wait(region.semaphore, region.value);
     * descriptorSet->setOffset(dynamic_buffer_object, region.offset);
     * drawContext->signal(region.semaphore, ++region.value);
     * buffer.endRead(region);
     * \endcode
     *
     * The rendering pipeline will wait (on the GPU) until the semaphore signals that
     * the region has been completely written before using it. Once the pipeline has
     * finished rendering its queue, the region will be released back into the pool
     * for writing.
     *
     * Note that synchronous reading is also possible, in which case the caller
     * should still wait on the semaphore, but need not signal it or update its value.
     * In either case, `TimedBuffer::endRead` should still be called to return
     * the region to the pool.
     */
    Region beginRead(tick_t desiredTime, tick_t earliestTime = 0) {
        std::unique_lock takeLock(stateLock);
        while (true) {
            while (ready.size() > 0) {
                Region region = ready.top();
                ready.pop();
                auto delta = absdelta(region.timestamp, desiredTime);
                if (region.timestamp <= earliestTime ||
                    ready.size() > 0 &&
                        absdelta(ready.top().timestamp, desiredTime) < delta) {
                    region.timestamp = 0;
                    unused.push_back(region);
                    continue;
                }
                else {
                    lastPresented = region.timestamp;
                    return region;
                }
            }
            readBufsAvailable.wait(takeLock);
        }
    }

    /**
     * Indicates that the region has been used for reading, with all semaphore
     * waits and signals properly submitted, and `Region::value` reflects the
     * correct value to wait on for reading to be considered complete.
     *
     * See `TimedBuffer::beginRead` for an example of how to use this function.
     */
    void endRead(Region region) {
        {
            std::lock_guard lock(stateLock);
            reading.push_back(region);
        }
        writeBufsAvailable.notify_one();
    }

    /**
     * Acquires a region suitable for writing a new frame. Note that the acquired
     * region may still be being read by another thread; therefore the caller
     * MUST wait on the associated semaphore before any actual writes to the
     * region occur. If writing is asynchronous, the semaphore MUST be signalled
     * at the next value when writing is complete, and `Region::value` must be set
     * to the value to be signalled before it is returned to the buffer. In all
     * cases the region MUST be returned using `TimedBuffer::endWrite` once all
     * all waits, signals, and writes are queued or complete. Idiomatically:
     *
     * \code
     * // asynchronous, worker is on the GPU or on another thread
     * auto region = buffer.beginWrite();
     * worker->queueWait(region.semaphore, region.value);
     * worker->queueWork(buffer.storage(), region.offset);
     * worker->queueSignal(region.semaphore, ++region.value);
     * buffer.endWrite(region);
     * \endcode
     *
     * \code
     * // synchronous
     * auto region = buffer.beginWrite();
     * region.semaphore->wait(region.value);
     * doWork(buffer.storage(), region.offset);
     * buffer.endWrite(region);
     * \endcode
     */
    Region beginWrite() {
        std::unique_lock takeLock(stateLock);
        while (true) {
            // Take unused regions in preference to ones that
            // might still be being read.
            if (unused.size() > 0) {
                Region region = unused.front();
                unused.pop_front();
                region.timestamp = ~0ul;
                return region;
            }
            if (reading.size() > 0) {
                Region region = reading.front();
                reading.pop_front();
                region.timestamp = ~0ul;
                return region;
            }
            // No buffers available, wait until one is returned.
            writeBufsAvailable.wait(takeLock);
        }
    }

    /**
     * Indicates that the region has been used for writing, with all semaphore
     * waits and signals properly queued, and `Region::value` reflects the
     * correct value to wait on for writing to be considered complete.
     *
     * See `TimedBuffer::beginWrite` for an example of how to use this function.
     */

    void endWrite(Region written) {
        if (written.timestamp == ~0ul)
            throw std::domain_error("buffer written with no timestamp");
        if (written.timestamp < lastPresented)
            return;
        {
            std::lock_guard lock(stateLock);
            ready.push(written);
        }
        readBufsAvailable.notify_one();
    }

   private:
    Timer m_timer;
    Buffer* buffer;
    size_t pageSize;
    tick_t lastPresented;
    std::mutex stateLock;
    std::condition_variable readBufsAvailable;
    std::condition_variable writeBufsAvailable;
    std::priority_queue<Region> ready;
    std::deque<Region> reading;
    std::deque<Region> unused;
};

} // namespace hotfish

#endif // INC_HOTFISH_BUFFERS_HPP