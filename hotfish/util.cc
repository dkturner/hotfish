#include <list>
#include <fstream>
#include <sstream>
#include <cassert>
#include <hotfish/hotfish.hpp>
#define HOTFISH_SAUCE
#include "common.hpp"


IResourcePool::~IResourcePool() {
    assert("object destructed without being disposed" && !this->isDisposed);
}

void IResourcePool::dispose()  {
    std::list<IResourcePool*> childrenToDispose(this->children.begin(), this->children.end());
    for (auto child : childrenToDispose)
        child->dispose();
    if (!this->isDisposed)
        this->dispose(true);
    this->isDisposed = true;
    if (this->parent != nullptr) {
        this->parent->detach(this);
        this->parent = nullptr;
    }
}

void IResourcePool::attach(IResourcePool* child) {
    if (this->isDisposed)
        throw std::runtime_error("cannot attached to disposed resource pool");
    this->children.insert(child);
    child->parent = this;
}

void IResourcePool::detach(IResourcePool* child) {
    child->parent = nullptr;
    this->children.erase(child);
}


namespace hotfish {
    Shader::Shader(const std::istream& stream)
    {
        std::ostringstream ss;
        ss << stream.rdbuf();
        const std::string& str = ss.str();
        this->array = std::vector<char>(str.begin(), str.end());
    }

    Shader Shader::fromFile(const std::string &filename)
    {
        std::ifstream file(filename);
        if (file.rdstate() & std::ios_base::failbit)
            throw std::runtime_error("file not found");
        return Shader(file);
    }
}