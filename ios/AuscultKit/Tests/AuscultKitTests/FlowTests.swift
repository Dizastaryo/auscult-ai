import Foundation
import XCTest
@testable import AuscultKit

@MainActor
final class LoginTests: XCTestCase {
    func json<T: Encodable>(_ v: T) -> Data { try! JSONCoding.encoder.encode(v) }

    func testWhatsAppLoginTakesTheSessionOnce() async throws {
        let started = try fixture("login_started"), pending = try fixture("login_pending"), verified = try fixture("login_verified")
        let t = QueueTransport([(200, started), (200, pending), (200, pending), (200, verified)])
        let tokens = MemoryTokenStore()
        let model = LoginModel(api: API(transport: t, tokens: tokens), sleep: { _ in })
        var signedIn: User?
        model.whenSignedIn { signedIn = $0 }
        let link = await model.start()
        XCTAssertEqual(link?.host, "wa.me")
        XCTAssertEqual(model.phase, .waiting)
        XCTAssertEqual(model.code?.count, 6)
        await model.waitForConfirmation()
        XCTAssertEqual(model.phase, .confirmed(phone: "+77011232145"))
        XCTAssertEqual(signedIn?.phone, "+77011232145")
        XCTAssertNotNil(tokens.load())
        XCTAssertEqual(t.seen.filter { $0.path.hasPrefix("/v1/auth/whatsapp/") }.count, 3)
        XCTAssertNotNil(t.seen[1].headers["X-Login-Secret"])
        XCTAssertNil(t.seen[1].headers["Authorization"])
    }

    func testExpiredCodeAsksToStartAgain() async throws {
        let expired = LoginPolled(status: "expired", expiresIn: 0, token: nil, user: nil)
        let t = QueueTransport([(200, try fixture("login_started")), (200, json(expired))])
        let model = LoginModel(api: API(transport: t, tokens: MemoryTokenStore()), sleep: { _ in })
        await model.start()
        await model.waitForConfirmation()
        guard case .failed(let text) = model.phase else { return XCTFail("\(model.phase)") }
        XCTAssertTrue(text.contains("2 минуты"))
    }

    func testShortOutageDoesNotEndTheWait() async throws {
        let verified = try fixture("login_verified")
        var calls = 0
        let flaky = FlakyTransport { calls += 1; return calls < 3 ? nil : (200, verified) }
        flaky.started = try fixture("login_started")
        let model = LoginModel(api: API(transport: flaky, tokens: MemoryTokenStore()), sleep: { _ in })
        await model.start()
        await model.waitForConfirmation()
        XCTAssertEqual(model.phase, .confirmed(phone: "+77011232145"))
        XCTAssertEqual(calls, 3)
    }

    func testServerCheckBeforeLogin() async {
        let options = Data(#"{"whatsapp":false,"demo":true}"#.utf8)
        let t = QueueTransport([(200, options)])
        let model = LoginModel(api: API(transport: t, tokens: MemoryTokenStore()), sleep: { _ in })
        await model.checkServer()
        XCTAssertEqual(model.options, LoginOptions(whatsapp: false, demo: true))
        XCTAssertEqual(t.seen.first?.path, "/v1/auth/options")
        await model.checkServer()                                   // no answer: out of reach, said in words
        guard case .unreachable(let text) = model.reach else { return XCTFail("\(model.reach)") }
        XCTAssertTrue(text.contains("Wi-Fi"))
        XCTAssertNil(model.options)
    }

    func testMockLoginTakesTheTestNumber() async throws {
        let options = Data(#"{"whatsapp":false,"demo":false,"mock":true}"#.utf8)
        let t = QueueTransport([(200, options), (200, try fixture("login_verified"))])
        let tokens = MemoryTokenStore()
        let model = LoginModel(api: API(transport: t, tokens: tokens), sleep: { _ in })
        var signedIn: User?
        model.whenSignedIn { signedIn = $0 }
        await model.checkServer()
        XCTAssertEqual(model.options?.isMock, true)
        await model.mock()
        XCTAssertEqual(t.seen.last?.path, "/v1/auth/mock")
        XCTAssertNil(t.seen.last?.headers["Authorization"])
        XCTAssertNotNil(signedIn)
        XCTAssertNotNil(tokens.load())
        let old = try JSONCoding.decoder.decode(LoginOptions.self, from: Data(#"{"whatsapp":true,"demo":false}"#.utf8))
        XCTAssertFalse(old.isMock)                       // a server without the mock says nothing about it
    }

    func testDemoLoginOffOnServer() async {
        let t = QueueTransport([(404, Data(#"{"error":{"code":"not_found","message":"Демо-вход выключен."}}"#.utf8))])
        let model = LoginModel(api: API(transport: t, tokens: MemoryTokenStore()), sleep: { _ in })
        await model.demo(code: "2468")
        XCTAssertEqual(model.phase, .failed("Демо-вход на сервере выключен."))
    }
}

/// First answer: the login start; then `next()` decides (nil = no connection).
final class FlakyTransport: Transport, @unchecked Sendable {
    var started: Data?
    let next: () -> (Int, Data)?
    init(_ next: @escaping () -> (Int, Data)?) { self.next = next }
    func send(_ r: HTTPRequest) async throws -> HTTPResponse {
        if r.method == "POST", let s = started { started = nil; return HTTPResponse(status: 200, body: s) }
        guard let (status, body) = next() else { throw URLError(.notConnectedToInternet) }
        return HTTPResponse(status: status, body: body)
    }
}

@MainActor
final class ChatTests: XCTestCase {
    func app() -> AppModel { AppModel(api: API(transport: MockServer(), tokens: MemoryTokenStore("mock-token"))) }

    func testFromGreetingToResult() async throws {
        let app = app()
        let chat = app.chat
        await chat.startNew()
        XCTAssertEqual(chat.messages.count, 1)
        XCTAssertEqual(chat.suggestions.first, "Проверить ребёнка")

        chat.draft = "Меня зовут Айгерим, хочу проверить дочку"
        await chat.sendDraft()
        XCTAssertEqual(chat.draft, "")
        let who = try XCTUnwrap(chat.openChoices?.choices)
        XCTAssertFalse(who.multiple)
        XCTAssertTrue(who.options.contains("Алия"))

        await chat.tap("Алия")
        let how = try XCTUnwrap(chat.openChoices?.choices)
        XCTAssertTrue(how.multiple)
        await chat.tap("Быстро устаёт")
        await chat.tap("Одышка при игре")
        await chat.tap("Одышка при игре")                 // tapped twice: unselected
        XCTAssertEqual(chat.picked, ["Быстро устаёт"])
        XCTAssertNotNil(chat.openChoices)                   // a multiple choice waits for "Готово"
        await chat.confirmPicked()
        XCTAssertEqual(chat.messages.filter(\.isMine).last?.text, "Быстро устаёт")

        let request = try XCTUnwrap(chat.activeRequest?.request)
        XCTAssertEqual(request.person, "Алия")
        XCTAssertFalse(chat.canUpload)
        chat.attach(.PV, fileName: "pv_alia.wav", data: WAV.make(seconds: 22))
        chat.attach(.AV, fileName: "quiet.wav", data: WAV.make(seconds: 3))
        XCTAssertEqual(chat.attachProblems[.AV], .tooShort)
        XCTAssertNotNil(chat.notice)
        chat.attach(.MV, fileName: "mv_alia.wav", data: WAV.make(seconds: 18))
        XCTAssertEqual(chat.attachments.count, 2)
        XCTAssertEqual(chat.attachments[.PV]?.info?.seconds ?? 0, 22, accuracy: 0.01)
        XCTAssertTrue(chat.canUpload)

        await chat.upload()
        XCTAssertNil(chat.activeRequest)
        XCTAssertTrue(chat.attachments.isEmpty)
        let card = try XCTUnwrap(chat.messages.compactMap(\.card).last)
        XCTAssertEqual(card.verdict, .signs)
        XCTAssertEqual(chat.anchor, chat.messages.first { $0.kind == .analysis }?.id)     // the screen stops at the card, not the text
        XCTAssertEqual(chat.messages.last?.plan?.specialist, "pediatric_cardiologist")
        XCTAssertEqual(chat.suggestions, ["Это опасно?", "Зачем эти обследования?", "Проверить ещё кого-то"])
        XCTAssertEqual(chat.subject?.name, "Алия")                          // the header says whom the chat is about
        await chat.recheck(personId: card.personId ?? "")
        XCTAssertNotNil(chat.activeRequest)                                 // "Записать ещё раз": a new card at once
    }

    func testSeveralFilesFindTheirPoints() async throws {
        let app = app()
        let chat = app.chat
        await chat.startNew()
        let people = try await app.api.people()
        await chat.check(person: try XCTUnwrap(people.first { $0.branch == .child }))
        XCTAssertNotNil(chat.activeRequest)
        chat.attach(files: [("x_MV.wav", WAV.make(seconds: 20)), ("recording.wav", WAV.make(seconds: 20)), ("y_AV.wav", WAV.make(seconds: 20)),
                            ("z_MV.wav", WAV.make(seconds: 20))])
        XCTAssertEqual(chat.attachments[.MV]?.fileName, "x_MV.wav")
        XCTAssertEqual(chat.attachments[.AV]?.fileName, "y_AV.wav")
        XCTAssertEqual(chat.attachments[.PV]?.fileName, "recording.wav")   // no point in the name: the first free one
        XCTAssertEqual(chat.attachments[.TV]?.fileName, "z_MV.wav")        // its point was taken: the next free one
        chat.attach(files: [("more.wav", WAV.make(seconds: 20))])
        XCTAssertEqual(chat.notice?.text.contains("не поместились"), true)
    }

    func testPaperclipSendsFilesIntoTheChat() async throws {
        let app = app()
        let chat = app.chat
        await chat.startNew()
        chat.addToOutbox([("test1_AV.wav", WAV.make(seconds: 20)), ("notes.txt", Data("hello".utf8)), ("short.wav", WAV.make(seconds: 2))])
        XCTAssertEqual(chat.outbox.map(\.name), ["test1_AV.wav"])        // the unusable ones are not added, and say why
        XCTAssertEqual(chat.notice?.text.contains("notes.txt"), true)
        XCTAssertTrue(chat.canSend)                                         // files alone can be sent
        await chat.sendDraft()
        XCTAssertTrue(chat.outbox.isEmpty)
        let sent = try XCTUnwrap(chat.messages.compactMap(\.sentFiles).last)
        XCTAssertEqual(sent.files.first?.point, .AV)
        let whose = try XCTUnwrap(chat.openChoices?.choices)                // the app asks whose they are, the family as buttons
        XCTAssertEqual(chat.messages.last(where: { $0.kind == .text })?.text, "Чьи это записи?")
        XCTAssertEqual(whose.options.last, "Другой человек")
        let alia = try XCTUnwrap(whose.options.first { $0.hasPrefix("Алия") })
        XCTAssertEqual(whose.whose?[alia], "p-alia")

        await chat.tap(alia)                                                 // the verdict at once, then the assistant's words
        XCTAssertNil(chat.busy)
        let kinds = chat.messages.suffix(4).map(\.kind)
        XCTAssertEqual(kinds, [.text, .analysis, .text, .plan])
        XCTAssertEqual(chat.messages.last(where: { $0.kind == .analysis })?.card?.person, "Алия")
        XCTAssertNil(chat.openChoices)

        chat.addToOutbox((0..<5).map { ("f\($0).wav", WAV.make(seconds: 20)) })
        XCTAssertEqual(chat.outbox.count, 4)
        chat.removeFromOutbox(chat.outbox[0].id)
        XCTAssertEqual(chat.outbox.count, 3)
        chat.addToOutbox([("voice.m4a", Data([0, 0, 0, 0x20] + Array("ftypM4A ".utf8) + [UInt8](repeating: 0, count: 8)))])
        XCTAssertEqual(chat.outbox.last?.name, "voice.m4a")                 // a phone's format goes to the server to be judged
    }

    func testChatThatDidNotOpenCanBeRetried() async {
        let chat = ChatModel(api: API(transport: QueueTransport([]), tokens: MemoryTokenStore("t")))
        await chat.startNew()
        XCTAssertNil(chat.chatId)
        XCTAssertEqual(chat.notice?.retry, true)
        XCTAssertEqual(chat.notice?.offline, true)
    }

    func testFilesThatDidNotGoComeBackUnderTheInput() async {
        let chat = ChatModel(api: API(transport: QueueTransport([(201, try! fixture("chat_new"))]), tokens: MemoryTokenStore("t")))
        await chat.startNew()
        chat.addToOutbox([("a_AV.wav", WAV.make(seconds: 20)), ("b.wav", WAV.make(seconds: 20))])
        chat.draft = "Это записи дочки"
        await chat.sendDraft()                                              // no connection: nothing is lost
        XCTAssertEqual(chat.outbox.map(\.name), ["a_AV.wav", "b.wav"])
        XCTAssertEqual(chat.draft, "Это записи дочки")
        XCTAssertFalse(chat.messages.contains { $0.kind == .files })
        XCTAssertEqual(chat.notice?.offline, true)
    }

    func testOfflineKeepsWhatWasTyped() async {
        let chat = ChatModel(api: API(transport: QueueTransport([(201, try! fixture("chat_new"))]), tokens: MemoryTokenStore("t")))
        await chat.startNew()
        chat.draft = "Привет"
        await chat.sendDraft()
        XCTAssertEqual(chat.draft, "Привет")
        XCTAssertEqual(chat.messages.count, 1)
        XCTAssertEqual(chat.notice?.offline, true)
    }

    func testUrgentInTheChat() async throws {
        let app = app()
        await app.chat.startNew()
        await app.chat.send("Давит в груди уже полчаса")
        XCTAssertEqual(app.chat.messages.compactMap(\.urgent).first?.reasons, ["chest_pain"])
    }

    func testHistoryAndProfile() async throws {
        let app = app()
        await app.launch()
        XCTAssertEqual(app.stage, .signedIn)
        let groups = app.history.groups()
        XCTAssertEqual(groups.first?.title, "Сегодня")
        XCTAssertEqual(groups.first?.chats.count, 2)
        XCTAssertEqual(groups.dropFirst().first?.title, "Вчера")
        app.history.query = "мама"
        XCTAssertEqual(app.history.groups().flatMap(\.chats).map(\.title), ["Мама, ритм"])
        XCTAssertEqual(app.profile.people.count, 3)
        let ok = await app.profile.save(PersonDraft(name: "Тимур", relation: "child", birthYear: 2024, birthMonth: 5), id: nil)
        XCTAssertTrue(ok)
        XCTAssertEqual(app.profile.people.last?.name, "Тимур")
        await app.signOut()
        XCTAssertEqual(app.stage, .signedOut)
        XCTAssertNil(app.api.tokens.load())
    }

    func testLaunchWithoutSessionShowsLogin() async {
        let app = AppModel(api: API(transport: MockServer(), tokens: MemoryTokenStore()))
        await app.launch()
        XCTAssertEqual(app.stage, .signedOut)
    }
}

/// Answers to one chat come back while another is open.
@MainActor
final class SwitchingChatsTests: XCTestCase {
    func testAnAnswerStaysInItsOwnChat() async throws {
        let app = AppModel(api: API(transport: MockServer(), tokens: MemoryTokenStore("mock-token")))
        let chat = app.chat
        await chat.open("h1")
        let before = chat.messages.count
        let sending = Task { await chat.send("Это опасно?") }
        await Task.yield()
        await chat.open("h2")                                  // the person switched while the assistant was answering
        await sending.value
        XCTAssertEqual(chat.chatId, "h2")
        XCTAssertFalse(chat.messages.contains { $0.text == "Это опасно?" }, "the question of h1 is not shown in h2")
        XCTAssertNil(chat.busy)
        await chat.open("h1")
        XCTAssertGreaterThan(chat.messages.count, before)     // the answer is in h1, where it belongs
    }
}


@MainActor
final class EmptyChatTests: XCTestCase {
    func testOpeningTheAppTwiceKeepsOneEmptyChat() async {
        let app = AppModel(api: API(transport: MockServer(), tokens: MemoryTokenStore("mock-token")))
        await app.chat.startNew()
        let first = app.chat.chatId
        await app.chat.startNew()
        XCTAssertEqual(app.chat.chatId, first)
        await app.history.refresh()
        XCTAssertFalse(app.history.chats.contains { $0.id == first })        // the history shows only chats with words in them
    }
}


@MainActor
final class ReloadTests: XCTestCase {
    func testBackInTheAppShowsWhatTheServerFinished() async {
        let server = MockServer()
        let api = API(transport: server, tokens: MemoryTokenStore("mock-token"))
        let chat = ChatModel(api: api)
        await chat.open("h1")
        let shown = chat.messages.count
        _ = try? await api.say("Что делать дальше?", in: "h1")            // answered on the server while the phone was away
        await chat.reload()
        XCTAssertGreaterThan(chat.messages.count, shown)
    }
}
