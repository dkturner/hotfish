#pragma once

class PyObjectReaderImpl : public std::streambuf {
   public:
    virtual ~PyObjectReaderImpl() = default;
    virtual void reset() = 0;
};

class PyBufferReaderImpl : public PyObjectReaderImpl {
   public:
    PyBufferReaderImpl(py::buffer bufObj) {
        bufInfo = bufObj.request();
        int chunkSize = bufInfo.itemsize;
        ptr = reinterpret_cast<uint8_t*>(bufInfo.ptr);
        end = ptr;
        for (int i = 0; i < bufInfo.ndim; ++i) {
            if (bufInfo.strides[i] == chunkSize) {
                // contiguous with prev dim
                int n = bufInfo.shape[i] * chunkSize;
                chunkSize = bufInfo.strides[i + 1];
                if (i < bufInfo.ndim - 1 && bufInfo.strides[i + 1] == n)
                    continue;  // collapse dim(i) into dim(i-1)
                pos.push_back(0);
                len.push_back(n);
                if (i < bufInfo.ndim - 1)
                    skipAfter.push_back(bufInfo.strides[i + 1] - n);
            } else {
                pos.push_back(0);
                len.push_back(chunkSize);
                skipAfter.push_back(bufInfo.strides[i] - chunkSize);
                chunkSize = bufInfo.strides[i];
            }
            end += bufInfo.strides[i] * bufInfo.shape[i];
        }
    }

    void reset() override {
        for (int i = 0; i < pos.size(); ++i) pos[i] = 0;
        ptr = reinterpret_cast<uint8_t*>(bufInfo.ptr);
    }

   protected:
    py::buffer_info bufInfo;
    std::vector<std::streamsize> pos;
    std::vector<std::streamsize> len;
    std::vector<std::streamsize> skipAfter;
    uint8_t* ptr;
    uint8_t* end;

    inline void advance() {
        for (int i = 0; i < pos.size() - 1; ++i) {
            if (pos[i] == len[i]) {
                ptr += skipAfter[i];
                pos[i] = 0;
                ++pos[i + 1];
            }
        }
    }

    std::streamsize xsgetn(char* s, std::streamsize n) override {
        std::streamsize total = 0;
        while (ptr != end && n > 0) {
            int chunkSize = std::min(n, len[0] - pos[0]);
            std::memcpy(s, ptr, chunkSize);
            total += chunkSize;
            n -= chunkSize;
            s += chunkSize;
            ptr += chunkSize;
            pos[0] += chunkSize;
            advance();
        }
        return total;
    }

    PyObjectReaderImpl::int_type underflow() override {
        if (ptr == end) return traits_type::eof();
        return traits_type::to_int_type(*ptr);
    }

    PyObjectReaderImpl::int_type uflow() override {
        if (ptr == end) return traits_type::eof();
        auto result = traits_type::to_int_type(*ptr);
        ++pos[0];
        advance();
        return result;
    }

    PyObjectReaderImpl::int_type pbackfail(int_type ch) override {
        if (ptr == reinterpret_cast<uint8_t*>(bufInfo.ptr))
            return traits_type::eof();
        --ptr;
        for (int i = 0; i < pos.size() - 1; ++i) {
            if (pos[i] > 0) {
                --pos[i];
                break;
            } else {
                ptr -= skipAfter[i];
                pos[i] = len[i] - 1;
            }
        }
        if (ch != traits_type::eof() && ch != *ptr) {
            ++ptr;
            ++pos[0];
            advance();
            return traits_type::eof();
        }
        return traits_type::to_int_type(*ptr);
    }

    std::streamsize showmanyc() override {
        int s = 1;
        std::streamsize total = 0;
        for (int i = 0; i < pos.size(); ++i) {
            total += (len[i] - pos[i]) * s;
            s *= len[i];
        }
        return total;
    }
};

class PyClassReaderImpl : public PyObjectReaderImpl {
   public:
    PyClassReaderImpl(py::object object) {
        for (auto it : object.attr("__dict__").attr("items")()) {
            py::tuple kv = py::cast<py::tuple>(*it);
            std::string s = py::str(kv[0]);
            if (s.size() == 0 || s[0] == '_' || kv[1].is_none()) continue;
            if (py::isinstance<py::buffer>(kv[1]))
                bufReaders.push_back(PyBufferReaderImpl(kv[1]));
        }
        index = 0;
    }

    void reset() override {
        for (int i = 0; i < bufReaders.size(); ++ i)
            bufReaders[i].reset();
        index = 0;
    }

   protected:
    std::vector<PyBufferReaderImpl> bufReaders;
    int index;

    std::streamsize xsgetn(char* s, std::streamsize n) override {
        std::streamsize total = 0;
        while (index < bufReaders.size() && n > 0) {
            auto inc = bufReaders[index].sgetn(s, n);
            n -= inc;
            s += inc;
            total += inc;
            if (n > 0) ++index;
        }
        return total;
    }

    PyObjectReaderImpl::int_type underflow() override {
        if (index == bufReaders.size()) return traits_type::eof();
        return bufReaders[index].sgetc();
    }

    PyObjectReaderImpl::int_type uflow() override {
        if (index == bufReaders.size()) return traits_type::eof();
        return bufReaders[index].sbumpc();
    }

    PyObjectReaderImpl::int_type pbackfail(int_type ch) override {
        if (index == bufReaders.size()) {
            if (index == 0) return traits_type::eof();
            --index;
            auto result = bufReaders[index].sputbackc(ch);
            if (result == traits_type::eof()) ++index;
            return result;
        }
        return bufReaders[index].sputbackc(ch);
    }

    std::streamsize showmanyc() override {
        std::streamsize total = 0;
        for (int i = index; i < bufReaders.size(); ++i)
            total += bufReaders[i].in_avail();
        return total;
    }
};

class PyObjectReader {
    PyObjectReaderImpl* buf;

   public:
    size_t byteCount;

    PyObjectReader(py::object object) {
        if (py::isinstance<py::buffer>(object)) {
            py::buffer pybuf = object;
            buf = new PyBufferReaderImpl(pybuf);
        } else {
            buf = new PyClassReaderImpl(object);
        }
        byteCount = buf->in_avail();
    }

    PyObjectReader(PyObjectReader&& moved) {
        this->buf = moved.buf;
        this->byteCount = moved.byteCount;
        moved.buf = nullptr;
    }

    ~PyObjectReader() {
        if (buf != nullptr) delete buf;
    }

    // TODO: not thread-safe
    operator std::istream() { 
        return std::istream(buf);
    }
};
