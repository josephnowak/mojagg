"""Optional split/merge strategy for unary, scalar-output reductions."""


trait CoreSplit:
    comptime Input: ImplicitlyCopyable & Deinitable
    comptime Output: ImplicitlyCopyable & Deinitable
    comptime Partial: TrivialRegisterPassable
    comptime block_elements: Int
    comptime min_elements: Int

    @staticmethod
    def accumulate(chunk: Self.Input) -> Self.Partial:
        ...

    @staticmethod
    def merge(left: Self.Partial, right: Self.Partial) -> Self.Partial:
        ...

    @staticmethod
    def finalize(partial: Self.Partial, mut destination: Self.Output):
        ...


struct UnsplitCore(CoreSplit):
    comptime Input = Int
    comptime Output = Int
    comptime Partial = Int
    comptime block_elements = 0
    comptime min_elements = 0

    @staticmethod
    def accumulate(chunk: Int) -> Int:
        return chunk

    @staticmethod
    def merge(left: Int, right: Int) -> Int:
        return left

    @staticmethod
    def finalize(partial: Int, mut destination: Int):
        pass
